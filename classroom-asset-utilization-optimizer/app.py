"""
classroom-asset-utilization-optimizer : FastAPI service  (port 9210)

POST /predict    -> rule checks (hard constraints) + ML peak-occupancy forecast for ONE session/room
POST /recommend  -> free rooms that satisfy all hard constraints, ranked by the ML model
POST /optimize   -> /predict, plus /recommend when the current assignment is not "Optimal"
GET  /health  /model-info  /

Design rule: hard constraints (seats, room type, equipment, double-booking) are deterministic
RULES; the ML model only forecasts the soft outcome (how full the room will really get).
Room attributes and the weekly timetable come from the facilities/timetable data
(here: derived from data/classroom-asset-utilization-optimizer-dataset.csv; in production: your facilities DB).
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator

PORT = 9210
BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "model" / "classroom-asset-utilization-optimizer-train.py"
MODEL_PATH = BASE_DIR / "model" / "classroom-asset-utilization-optimizer-model.pkl"
DATA_PATH = BASE_DIR / "data" / "classroom-asset-utilization-optimizer-dataset.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("classroom-asset-utilization-optimizer")


# ------------------------------------------------------------------ load shared code, model, data
def _load_train_module():
    spec = importlib.util.spec_from_file_location("classroom_asset_utilization_optimizer_train", TRAIN_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


core = _load_train_module()          # build_features(), parse_equipment(): ONE implementation for train + serve
for _p in (MODEL_PATH, DATA_PATH):
    if not _p.exists():
        raise RuntimeError(f"Missing {_p}. Run the data generator and the train script first (see README).")

package = joblib.load(MODEL_PATH)    # trusted, self-produced artefact only (pickle)
model = package["model"]
if package["features"] != core.FEATURES:
    raise RuntimeError("Model feature list differs from model/classroom-asset-utilization-optimizer-train.py - retrain the model.")
CLASSES = list(model.classes_)

_data = core.load_dataset(DATA_PATH)
_room_cols = ["Building_Name", "Room_Number", "Room_Type", "Room_Capacity", "Room_Equipment"]
_rooms = _data[_room_cols].drop_duplicates()
if _rooms.duplicated(["Building_Name", "Room_Number"]).any():
    raise RuntimeError("Room master is inconsistent: a room has more than one set of attributes.")
INVENTORY = {(r.Building_Name, str(r.Room_Number)): {
    "Building_Name": r.Building_Name, "Room_Number": str(r.Room_Number), "Room_Type": r.Room_Type,
    "Room_Capacity": int(r.Room_Capacity), "Room_Equipment": r.Room_Equipment} for r in _rooms.itertuples()}
BUSY: dict[tuple, set] = {}          # (building, room, day, slot) -> sections that occupy it every week
for r in _data[["Building_Name", "Room_Number", "Days_of_Week", "Time_Slot", "Section_ID"]].itertuples(index=False):
    BUSY.setdefault((r[0], str(r[1]), r[2], r[3]), set()).add(r[4])

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
TIME_SLOTS = sorted(_data["Time_Slot"].unique())
EQUIPMENT = sorted({e for v in INVENTORY.values() for e in core.parse_equipment(v["Room_Equipment"])})
MAX_WEEK = int(_data["Week_Of_Term"].max())
log.info("Loaded model (%s), %d rooms, %d timetable slots", package["data_source"], len(INVENTORY), len(BUSY))


# ------------------------------------------------------------------ schemas
RoomType = Literal["Classroom", "Lecture Hall", "Computer Lab", "Science Lab", "Seminar Hall"]
Day = Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


class SessionBase(BaseModel):
    Course_ID: str = Field(pattern=r"^[A-Za-z]{2,5}\d{3}$", examples=["CSE201"])
    Section_Type: Literal["Lecture", "Lab"]
    Enrolled_Students: int = Field(ge=1, le=1000, description="Registrar headcount for the section")
    Days_of_Week: Day
    Time_Slot: str = Field(examples=["10:00-11:00"])
    Week_Of_Term: int = Field(ge=1, description="Teaching week of the term")
    Required_Room_Type: RoomType
    Required_Equipment: list[str] = Field(default_factory=list)
    Section_ID: Optional[str] = Field(None, description="If given, the section's own booking is not a conflict")
    Prev_Sessions_Observed: int = Field(0, ge=0, le=100, description="Earlier sessions with a valid sensor count")
    Prev_Mean_Occupancy_Rate: Optional[float] = Field(None, ge=0, le=1.5, description="mean(peak/enrolled) of earlier sessions")
    Prev_Last_Occupancy_Rate: Optional[float] = Field(None, ge=0, le=1.5, description="peak/enrolled of latest earlier session")

    @field_validator("Time_Slot")
    @classmethod
    def _slot(cls, v):
        if v not in TIME_SLOTS:
            raise ValueError(f"Time_Slot must be one of {TIME_SLOTS}")
        return v

    @field_validator("Week_Of_Term")
    @classmethod
    def _week(cls, v):
        if v > MAX_WEEK:
            raise ValueError(f"Week_Of_Term must be 1..{MAX_WEEK} (range the model was trained on)")
        return v

    @field_validator("Required_Equipment")
    @classmethod
    def _eq(cls, v):
        bad = sorted(set(v) - set(EQUIPMENT))
        if bad:
            raise ValueError(f"Unknown equipment {bad}; allowed: {EQUIPMENT}")
        return sorted(set(v))

    @model_validator(mode="after")
    def _history(self):
        if self.Prev_Sessions_Observed == 0:
            if self.Prev_Mean_Occupancy_Rate is not None or self.Prev_Last_Occupancy_Rate is not None:
                raise ValueError("Prev_*_Occupancy_Rate must be omitted when Prev_Sessions_Observed = 0")
        elif self.Prev_Mean_Occupancy_Rate is None or self.Prev_Last_Occupancy_Rate is None:
            raise ValueError("Prev_Mean/Last_Occupancy_Rate are required when Prev_Sessions_Observed > 0")
        return self


class PredictRequest(SessionBase):
    Building_Name: str
    Room_Number: str
    Room_Capacity: Optional[int] = Field(None, ge=1, description="Only needed for rooms missing from the inventory")
    Room_Type: Optional[RoomType] = None
    Room_Equipment: Optional[list[str]] = None


class RecommendRequest(SessionBase):
    Current_Building_Name: Optional[str] = None
    Current_Room_Number: Optional[str] = None
    top_n: int = Field(5, ge=1, le=20)


# ------------------------------------------------------------------ logic
def _raw_frame(req: SessionBase, rooms: list[dict]) -> pd.DataFrame:
    base = req.model_dump(exclude={"top_n", "Section_ID", "Building_Name", "Room_Number", "Room_Capacity",
                                   "Room_Type", "Room_Equipment", "Current_Building_Name", "Current_Room_Number"})
    base["Required_Equipment"] = core.EQ_SEP.join(req.Required_Equipment) or core.NO_EQUIPMENT
    return pd.DataFrame([{**base, **{k: v for k, v in r.items() if k in ("Room_Type", "Room_Capacity", "Room_Equipment")}}
                         for r in rooms])


def _forecast(req: SessionBase, rooms: list[dict]) -> list[dict]:
    X = core.build_features(_raw_frame(req, rooms))
    proba = model.predict_proba(X)
    out = []
    for row in proba:
        probs = {str(c): round(float(p), 4) for c, p in zip(CLASSES, row)}
        out.append({"utilization_status": max(probs, key=probs.get), "probabilities": probs})
    return out


def _rule_checks(req: SessionBase, room: dict) -> dict:
    missing = sorted(set(req.Required_Equipment) - core.parse_equipment(room["Room_Equipment"]))
    others = BUSY.get((room["Building_Name"], room["Room_Number"], req.Days_of_Week, req.Time_Slot), set()) - {req.Section_ID}
    issues = []
    if req.Enrolled_Students > room["Room_Capacity"]:
        issues.append("capacity_exceeded")
    if others:
        issues.append("room_double_booked")
    if req.Required_Room_Type != room["Room_Type"]:
        issues.append("room_type_mismatch")
    if missing:
        issues.append("equipment_missing")
    return {"seats_ok": "capacity_exceeded" not in issues, "room_free_at_slot": not others,
            "room_type_ok": "room_type_mismatch" not in issues, "missing_equipment": missing, "issues": issues}


def _final_status(issues: list[str], ml_status: str) -> tuple[str, str]:
    if "capacity_exceeded" in issues:
        return "Overcapacity Alert", "rules"
    if "room_double_booked" in issues:
        return "Room Conflict", "rules"
    if "room_type_mismatch" in issues or "equipment_missing" in issues:
        return "Facility Mismatch", "rules"
    return ml_status, "ml"


def _resolve_room(req: PredictRequest) -> dict:
    key = (req.Building_Name, req.Room_Number)
    if key in INVENTORY:
        room = dict(INVENTORY[key])
        if req.Room_Capacity is not None and req.Room_Capacity != room["Room_Capacity"]:
            raise HTTPException(422, f"Room_Capacity {req.Room_Capacity} contradicts the facilities register ({room['Room_Capacity']})")
        if req.Room_Type is not None and req.Room_Type != room["Room_Type"]:
            raise HTTPException(422, f"Room_Type {req.Room_Type} contradicts the facilities register ({room['Room_Type']})")
        return room
    if req.Room_Capacity is None or req.Room_Type is None or req.Room_Equipment is None:
        raise HTTPException(422, "Unknown room: supply Room_Capacity, Room_Type and Room_Equipment for rooms not in the register")
    bad = sorted(set(req.Room_Equipment) - set(EQUIPMENT))
    if bad:
        raise HTTPException(422, f"Unknown equipment {bad}; allowed: {EQUIPMENT}")
    return {"Building_Name": req.Building_Name, "Room_Number": req.Room_Number, "Room_Type": req.Room_Type,
            "Room_Capacity": req.Room_Capacity, "Room_Equipment": core.EQ_SEP.join(sorted(set(req.Room_Equipment))) or core.NO_EQUIPMENT}


def _predict(req: PredictRequest) -> dict:
    room = _resolve_room(req)
    checks = _rule_checks(req, room)
    try:
        ml = _forecast(req, [room])[0]
    except Exception:
        log.exception("prediction failed")
        raise HTTPException(500, "Prediction failed; see server log")
    status, source = _final_status(checks["issues"], ml["utilization_status"])
    return {
        "room": {"building": room["Building_Name"], "room": room["Room_Number"], "type": room["Room_Type"],
                 "capacity": room["Room_Capacity"], "equipment": sorted(core.parse_equipment(room["Room_Equipment"]))},
        "planned_utilization_pct": round(req.Enrolled_Students / room["Room_Capacity"] * 100, 2),
        "rule_checks": checks,
        "ml_forecast": ml,
        "final_status": status,
        "decision_source": source,
    }


def _recommend(req: SessionBase, current: Optional[tuple], top_n: int) -> dict:
    cands = []
    for key, room in INVENTORY.items():
        if key == current:
            continue
        if room["Room_Capacity"] < req.Enrolled_Students or room["Room_Type"] != req.Required_Room_Type:
            continue
        if set(req.Required_Equipment) - core.parse_equipment(room["Room_Equipment"]):
            continue
        if BUSY.get((room["Building_Name"], room["Room_Number"], req.Days_of_Week, req.Time_Slot), set()) - {req.Section_ID}:
            continue
        cands.append(room)
    if not cands:
        return {"recommendations": [], "message": "No free room satisfies seats, room type and equipment at this day/time."}
    forecasts = _forecast(req, cands)
    ranked = sorted(zip(cands, forecasts), key=lambda t: (-t[1]["probabilities"].get("Optimal", 0), t[0]["Room_Capacity"]))
    return {"recommendations": [{
        "building": r["Building_Name"], "room": r["Room_Number"], "type": r["Room_Type"], "capacity": r["Room_Capacity"],
        "equipment": sorted(core.parse_equipment(r["Room_Equipment"])),
        "planned_utilization_pct": round(req.Enrolled_Students / r["Room_Capacity"] * 100, 2),
        "ml_forecast": f, "seat_surplus": r["Room_Capacity"] - req.Enrolled_Students,
    } for r, f in ranked[:top_n]], "message": f"{len(cands)} eligible free rooms; ranked by P(Optimal)."}


# ------------------------------------------------------------------ app
app = FastAPI(title="Classroom Asset Utilization Optimizer API", version="3.0.0",
              description="Hard-constraint rules + CatBoost peak-occupancy forecast. Model trained on SYNTHETIC data unless retrained.")
if os.getenv("CORS_ORIGINS"):
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in os.environ["CORS_ORIGINS"].split(",")],
                       allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/")
def home():
    return {"service": "Classroom Asset Utilization Optimizer API", "docs": "/docs", "port": PORT, "data_source": package["data_source"]}


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True, "rooms": len(INVENTORY), "timetable_slots": len(BUSY)}


@app.get("/model-info")
def model_info():
    return {"model": "CatBoostClassifier", "classes": CLASSES, "features": package["features"],
            "categorical_features": package["categorical_features"], "label_policy": package["thresholds"],
            "data_source": package["data_source"], "trained_at": package["trained_at"],
            "holdout_metrics": package["holdout_metrics"], "allowed_time_slots": TIME_SLOTS,
            "allowed_equipment": EQUIPMENT,
            "warning": "Metrics are from synthetic data; validate on real sensor data before relying on predictions."}


@app.post("/predict")
def predict(req: PredictRequest):
    return {"status": "success", **_predict(req)}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    cur = (req.Current_Building_Name, req.Current_Room_Number) if req.Current_Building_Name and req.Current_Room_Number else None
    return {"status": "success", **_recommend(req, cur, req.top_n)}


@app.post("/optimize")
def optimize(req: PredictRequest):
    result = _predict(req)
    if result["final_status"] == "Optimal":
        rec = {"recommendations": [], "message": "Current assignment is acceptable; no change suggested."}
    else:
        rec = _recommend(req, (req.Building_Name, req.Room_Number), 5)
    return {"status": "success", **result, **rec}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
