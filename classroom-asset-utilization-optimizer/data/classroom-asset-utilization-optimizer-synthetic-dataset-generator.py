#!/usr/bin/env python3
"""
Synthetic classroom-utilization dataset generator  (classroom-asset-utilization-optimizer)

WHAT IS SIMULATED
-----------------
One row = one timetabled class SESSION (a section meeting in a given week) together
with the OUTCOME that a people-counter / door-sensor would have measured.

The generator follows the real-world causal order, NOT "label first":

    campus (rooms)  ->  sections (enrolment demand)  ->  conflict-free timetable
        ->  attendance process (noisy, hidden drivers)  ->  measured peak occupancy
        ->  label derived from the measurement by a documented policy

Features are things known BEFORE the session starts (registrar, facilities master,
timetable, asset register, earlier sensor readings).  The label is computed afterwards
from the measured peak occupancy, so it is never a deterministic function of features.

FORMULAS
--------
planned utilisation (%)  = Enrolled_Students / Room_Capacity * 100
attendance rate  a       = sigmoid( b0 + section + instructor + kind + level + size
                                    + slot + day + week + fit + noise )
attendees                ~ Binomial(Enrolled_Students, a)
guests                   ~ Poisson(0.02 * Enrolled_Students)          (cross-registered / auditors)
true peak occupancy      = min(attendees + guests, floor(1.10 * Room_Capacity))   (standing room limit)
measured peak occupancy  = round(true peak * (1 + N(0, 0.03)))        (counter error), 1.5 % sensor outages -> NaN
Peak_Occupancy_Pct       = Peak_Occupancy / Room_Capacity * 100
Utilization_Status       = Underutilized  if Peak_Occupancy_Pct <  40
                           Overcrowded    if Peak_Occupancy_Pct >  90
                           Optimal        otherwise
Prev_*  history features = statistics of Peak_Occupancy / Enrolled_Students over the
                           EARLIER sessions of the same section only (no look-ahead).

Everything printed to the terminal; the only file written is the dataset CSV itself.
Run:  python classroom-asset-utilization-optimizer-synthetic-dataset-generator.py [--sections 420 --seed 42]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Constants (shared vocabulary)
# --------------------------------------------------------------------------------------
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
HOURS = list(range(8, 17))                                   # 08:00 ... 16:00 start
TIME_SLOTS = [f"{h:02d}:00-{h + 1:02d}:00" for h in HOURS]
N_WEEKS = 15
MIDTERM_WEEK = 8

UNDER_THRESHOLD = 0.40        # policy: below 40 % of seats used at peak  -> Underutilized
OVER_THRESHOLD = 0.90         # policy: above 90 % of seats used at peak  -> Overcrowded
MAX_OCCUPANCY_FACTOR = 1.10   # at most 110 % of seats (standing / floor) physically possible
SENSOR_OUTAGE_RATE = 0.015
PLANNING_BUFFER = 1.10        # planners leave ~10 % head-room for add/drop growth
P_PLANNER_RELAX = 0.06        # share of sections where the planner accepts a sub-optimal room

NO_EQUIPMENT = "NO_EQUIPMENT"  # NOT the string "None": pandas would silently read that as NaN
EQ_SEP = "|"

STATUS_UNDER, STATUS_OPT, STATUS_OVER = "Underutilized", "Optimal", "Overcrowded"

# --------------------------------------------------------------------------------------
# Campus master data (facilities register + asset register)
# --------------------------------------------------------------------------------------
BUILDING_LAYOUT = {
    "Engineering Block":        {"Classroom": 4, "Lecture Hall": 1, "Computer Lab": 3},
    "Computer Science Block":   {"Computer Lab": 6, "Classroom": 3, "Seminar Hall": 2},
    "Science Hall":             {"Science Lab": 6, "Lecture Hall": 2, "Classroom": 2},
    "Arts Building":            {"Classroom": 6, "Seminar Hall": 3, "Lecture Hall": 1},
    "Management Block":         {"Classroom": 5, "Seminar Hall": 3, "Lecture Hall": 2},
    "Life Sciences Complex":    {"Science Lab": 6, "Classroom": 3, "Lecture Hall": 1},
    "Mathematics Building":     {"Classroom": 5, "Seminar Hall": 2, "Lecture Hall": 1},
    "Technology Center":        {"Computer Lab": 5, "Classroom": 3, "Lecture Hall": 1},
    "Academic Learning Center": {"Lecture Hall": 3, "Classroom": 6, "Seminar Hall": 2},
}

# seats are real, discrete sizes; equipment probability = chance a room of this type has it
ROOM_SPECS = {
    "Classroom":    {"caps": [30, 36, 40, 45, 48, 50, 60, 64, 70],
                     "equip": {"Projector": 0.90, "Smart Board": 0.30}},
    "Lecture Hall": {"caps": [90, 100, 120, 150, 180, 200, 240],
                     "equip": {"Projector": 1.00, "Smart Board": 0.20}},
    "Computer Lab": {"caps": [24, 28, 30, 32, 36, 40, 48],
                     "equip": {"Computers": 1.00, "Projector": 0.85}},
    "Science Lab":  {"caps": [20, 24, 25, 28, 30, 32],
                     "equip": {"Lab Equipment": 1.00, "Specialized Lab Equipment": 0.40, "Projector": 0.50}},
    "Seminar Hall": {"caps": [12, 16, 20, 24, 30, 36, 40],
                     "equip": {"Projector": 0.95, "Smart Board": 0.40}},
}

# (course_id, name, relative number of sections, [(kind, room type, required equipment, weight)])
COURSES = [
    ("CSE101", "Introduction to Computer Science", 6, [("Lecture", "Lecture Hall", ("Projector",), .55), ("Lab", "Computer Lab", ("Computers",), .45)]),
    ("CSE201", "Data Structures", 4, [("Lecture", "Classroom", ("Projector",), .50), ("Lab", "Computer Lab", ("Computers",), .50)]),
    ("CSE301", "Machine Learning", 3, [("Lecture", "Classroom", ("Projector",), .50), ("Lab", "Computer Lab", ("Computers",), .50)]),
    ("CSE302", "Artificial Intelligence", 3, [("Lecture", "Classroom", ("Projector",), .50), ("Lab", "Computer Lab", ("Computers",), .50)]),
    ("CSE401", "Deep Learning", 2, [("Lecture", "Seminar Hall", ("Projector",), .50), ("Lab", "Computer Lab", ("Computers", "Projector"), .50)]),
    ("CSE402", "Computer Vision", 2, [("Lecture", "Seminar Hall", ("Projector",), .50), ("Lab", "Computer Lab", ("Computers", "Projector"), .50)]),
    ("ECE201", "Digital Electronics", 3, [("Lecture", "Classroom", ("Projector",), .55), ("Lab", "Science Lab", ("Lab Equipment",), .45)]),
    ("MATH101", "College Mathematics", 6, [("Lecture", "Lecture Hall", ("Projector",), .55), ("Lecture", "Classroom", ("Smart Board",), .45)]),
    ("MATH201", "Advanced Mathematics", 3, [("Lecture", "Classroom", ("Smart Board",), .70), ("Lecture", "Seminar Hall", (), .30)]),
    ("PHY101", "Engineering Physics", 5, [("Lecture", "Lecture Hall", ("Projector",), .60), ("Lab", "Science Lab", ("Lab Equipment",), .40)]),
    ("CHEM101", "General Chemistry", 5, [("Lecture", "Lecture Hall", ("Projector",), .50), ("Lab", "Science Lab", ("Lab Equipment", "Specialized Lab Equipment"), .50)]),
    ("BIO101", "Biology", 5, [("Lecture", "Lecture Hall", ("Projector",), .50), ("Lab", "Science Lab", ("Lab Equipment",), .50)]),
    ("BUS200", "Principles of Finance", 4, [("Lecture", "Classroom", ("Projector",), .60), ("Lecture", "Seminar Hall", ("Projector",), .40)]),
    ("ECON201", "Microeconomics", 4, [("Lecture", "Classroom", ("Projector",), .60), ("Lecture", "Lecture Hall", ("Projector",), .40)]),
    ("ENG101", "Academic Writing", 5, [("Lecture", "Classroom", ("Smart Board",), .65), ("Lecture", "Seminar Hall", (), .35)]),
    ("MECH201", "Mechanical Engineering", 3, [("Lecture", "Classroom", ("Projector",), .55), ("Lab", "Science Lab", ("Lab Equipment",), .45)]),
    ("AI401", "Advanced Artificial Intelligence", 2, [("Lecture", "Seminar Hall", ("Projector",), .50), ("Lab", "Computer Lab", ("Computers",), .50)]),
    ("DATA301", "Data Analytics", 3, [("Lecture", "Classroom", ("Projector",), .40), ("Lab", "Computer Lab", ("Computers", "Projector"), .60)]),
]

# Demand-side behaviour of the timetable (not tied to any label)
SLOT_POPULARITY = np.array([.05, .13, .17, .15, .08, .12, .14, .10, .06])
SLOT_POPULARITY = SLOT_POPULARITY / SLOT_POPULARITY.sum()
SLOT_EFFECT = {8: -.45, 9: .05, 10: .15, 11: .10, 12: -.30, 13: -.10, 14: -.15, 15: -.30, 16: -.50}
DAY_EFFECT = {"Monday": -.10, "Tuesday": .05, "Wednesday": .05, "Thursday": .0, "Friday": -.40}


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def encode_equipment(items) -> str:
    return EQ_SEP.join(sorted(items)) if len(items) else NO_EQUIPMENT


def parse_equipment(value) -> frozenset:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return frozenset()
    value = str(value).strip()
    if value in ("", NO_EQUIPMENT):
        return frozenset()
    return frozenset(x.strip() for x in value.split(EQ_SEP) if x.strip())


def status_from_ratio(ratio: float) -> str:
    if ratio < UNDER_THRESHOLD:
        return STATUS_UNDER
    if ratio > OVER_THRESHOLD:
        return STATUS_OVER
    return STATUS_OPT


# --------------------------------------------------------------------------------------
# 1. Campus
# --------------------------------------------------------------------------------------
def build_campus(campus_seed: int = 7) -> pd.DataFrame:
    """Facilities master: every (Building, Room) is ONE physical room with fixed attributes."""
    rng = np.random.default_rng(campus_seed)
    rooms = []
    for building, layout in BUILDING_LAYOUT.items():
        used: set[str] = set()
        for room_type, count in layout.items():
            spec = ROOM_SPECS[room_type]
            for _ in range(count):
                while True:
                    number = f"{int(rng.integers(1, 4))}{int(rng.integers(1, 30)):02d}"
                    if number not in used:
                        used.add(number)
                        break
                equipment = {e for e, p in spec["equip"].items() if rng.random() < p}
                rooms.append({
                    "Building_Name": building,
                    "Room_Number": number,
                    "Room_Type": room_type,
                    "Room_Capacity": int(rng.choice(spec["caps"])),
                    "Room_Equipment": encode_equipment(equipment),
                })
    return pd.DataFrame(rooms)


# --------------------------------------------------------------------------------------
# 2. Sections (registrar demand)
# --------------------------------------------------------------------------------------
def _projected_enrollment(rng, kind: str, room_type: str, level: int) -> int:
    """Enrolment projected when the timetable is built (sized to the kind of room it needs)."""
    if kind == "Lab":
        if room_type == "Computer Lab":
            n = rng.normal(29, 5); lo, hi = 14, 46
        else:
            n = rng.normal(24, 4); lo, hi = 12, 31
    elif room_type == "Lecture Hall":
        n = rng.lognormal(math.log({1: 130, 2: 110, 3: 100, 4: 95}[level // 100]), 0.28); lo, hi = 70, 235
    elif room_type == "Seminar Hall":
        n = rng.normal(22, 6); lo, hi = 8, 38
    else:  # Classroom
        n = rng.lognormal(math.log({1: 48, 2: 42, 3: 36, 4: 28}[level // 100]), 0.28); lo, hi = 12, 68
    return int(np.clip(round(n), lo, hi))


def _census_enrollment(rng, projected: int) -> int:
    """Add/drop changes enrolment AFTER the room was assigned (source of real over/under-capacity)."""
    r = rng.random()
    if r < 0.10:
        growth = rng.uniform(0.08, 0.30)       # late surge
    elif r < 0.18:
        growth = -rng.uniform(0.20, 0.45)      # weak demand / drops
    else:
        growth = rng.normal(0.0, 0.05)
    return max(5, int(round(projected * (1 + growth))))


def build_sections(rng, n_sections: int) -> list[dict]:
    weights = np.array([c[2] for c in COURSES], dtype=float)
    weights /= weights.sum()
    counters: dict[str, int] = {}
    sections = []
    for idx in rng.choice(len(COURSES), size=n_sections, p=weights):
        course_id, name, _, formats = COURSES[idx]
        fw = np.array([f[3] for f in formats], dtype=float)
        kind, room_type, equipment, _ = formats[int(rng.choice(len(formats), p=fw / fw.sum()))]
        level = int(course_id[len(course_id.rstrip("0123456789"))]) * 100
        counters[course_id] = counters.get(course_id, 0) + 1
        sections.append({
            "Section_ID": f"{course_id}-{kind[0]}{counters[course_id]:02d}",
            "Course_ID": course_id,
            "Course_Name": name,
            "Department": course_id.rstrip("0123456789"),
            "Course_Level": level,
            "Section_Type": kind,
            "Required_Room_Type": room_type,
            "Required_Equipment": tuple(equipment),
            "Projected_Enrollment": _projected_enrollment(rng, kind, room_type, level),
        })
    return sections


# --------------------------------------------------------------------------------------
# 3. Conflict-free timetable
# --------------------------------------------------------------------------------------
def _meeting_days(rng, kind: str) -> tuple:
    if kind == "Lab":
        return (DAYS[int(rng.choice(5, p=[.22, .22, .22, .22, .12]))],)
    pattern = int(rng.choice(3, p=[.40, .40, .20]))
    return [("Monday", "Wednesday"), ("Tuesday", "Thursday"), ("Monday", "Wednesday", "Friday")][pattern]


def _pick_room(rng, stage, section, free, r_type, r_cap, r_eq):
    enrol, req_type, req_eq = section["Projected_Enrollment"], section["Required_Room_Type"], frozenset(section["Required_Equipment"])
    if stage == 1:     # proper room: right type, equipment present, enough seats
        cands = [i for i in free if r_type[i] == req_type and req_eq <= r_eq[i] and r_cap[i] >= PLANNING_BUFFER * enrol]
        if not cands:
            return None
        if rng.random() < 0.70:                       # planners usually take the tightest fit ...
            return min(cands, key=lambda i: (r_cap[i] - enrol, rng.random()))
        return cands[int(rng.integers(len(cands)))]   # ... but not always (convenience, proximity)
    if stage == 2:     # relaxed: any free room with enough seats (may mismatch type/equipment)
        cands = [i for i in free if r_cap[i] >= enrol]
        if not cands:
            return None
        w = np.array([3.0 if r_type[i] == req_type else 1.0 for i in cands])
        return cands[int(rng.choice(len(cands), p=w / w.sum()))]
    cands = [i for i in free if r_type[i] == req_type and r_cap[i] >= 0.6 * enrol]   # stage 3: squeeze in
    return max(cands, key=lambda i: r_cap[i]) if cands else None


def schedule_sections(rng, sections, rooms: pd.DataFrame) -> tuple[list[dict], int]:
    r_type = rooms["Room_Type"].tolist()
    r_cap = rooms["Room_Capacity"].to_numpy()
    r_eq = [parse_equipment(x) for x in rooms["Room_Equipment"]]
    n_rooms = len(rooms)

    depts = sorted({s["Department"] for s in sections})
    pools = {}
    next_id = 1001
    for d in depts:
        n_d = sum(1 for s in sections if s["Department"] == d)
        k = max(4, math.ceil(n_d / 3.5))                 # ~3.5 sections per instructor
        pools[d] = [f"INST-{next_id + j}" for j in range(k)]
        next_id += k
    instr_effect = {i: float(rng.normal(0, 0.20)) for p in pools.values() for i in p}

    room_busy, inst_busy = set(), set()
    order = sorted(range(len(sections)), key=lambda i: -sections[i]["Projected_Enrollment"] + rng.normal(0, 10))
    placed, failures = [], 0
    for i in order:
        s = sections[i]
        start_stage = 2 if rng.random() < P_PLANNER_RELAX else 1
        for attempt in range(90):
            stage = max(start_stage, 1 if attempt < 35 else 2 if attempt < 65 else 3)
            days = _meeting_days(rng, s["Section_Type"])
            hour = int(rng.choice(HOURS, p=SLOT_POPULARITY))
            pool = pools[s["Department"]]
            instr = pool[int(rng.integers(len(pool)))]
            if any((instr, d, hour) in inst_busy for d in days):
                continue
            free = [r for r in range(n_rooms) if all((r, d, hour) not in room_busy for d in days)]
            room = _pick_room(rng, stage, s, free, r_type, r_cap, r_eq)
            if room is None:
                continue
            for d in days:
                room_busy.add((room, d, hour)); inst_busy.add((instr, d, hour))
            placed.append({**s, "days": days, "hour": hour, "room": room, "Instructor_ID": instr,
                           "instr_effect": instr_effect[instr],
                           "Enrolled_Students": _census_enrollment(rng, s["Projected_Enrollment"]),
                           "section_effect": float(rng.normal(0, 0.40))})
            break
        else:
            failures += 1
    return placed, failures


# --------------------------------------------------------------------------------------
# 4. Attendance process + sensor measurement
# --------------------------------------------------------------------------------------
def simulate_sessions(rng, placed: list[dict], rooms: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in placed:
        room = rooms.iloc[s["room"]]
        req_eq, room_eq = frozenset(s["Required_Equipment"]), parse_equipment(room["Room_Equipment"])
        for week in range(1, N_WEEKS + 1):
            for day in s["days"]:
                rows.append({
                    "Section_ID": s["Section_ID"], "Course_ID": s["Course_ID"], "Course_Name": s["Course_Name"],
                    "Section_Type": s["Section_Type"], "Instructor_ID": s["Instructor_ID"],
                    "Week_Of_Term": week, "Days_of_Week": day,
                    "Time_Slot": TIME_SLOTS[HOURS.index(s["hour"])],
                    "Building_Name": room["Building_Name"], "Room_Number": room["Room_Number"],
                    "Room_Type": room["Room_Type"], "Room_Capacity": int(room["Room_Capacity"]),
                    "Room_Equipment": room["Room_Equipment"],
                    "Required_Room_Type": s["Required_Room_Type"],
                    "Required_Equipment": encode_equipment(req_eq),
                    "Enrolled_Students": s["Enrolled_Students"],
                    # hidden drivers (NOT written to the CSV)
                    "_u": s["section_effect"], "_v": s["instr_effect"], "_level": s["Course_Level"],
                    "_type_mismatch": int(s["Required_Room_Type"] != room["Room_Type"]),
                    "_eq_short": len(req_eq - room_eq),
                })
    df = pd.DataFrame(rows)
    n = len(df)
    enrolled = df["Enrolled_Students"].to_numpy()
    cap = df["Room_Capacity"].to_numpy()
    hour = df["Time_Slot"].str.slice(0, 2).astype(int).to_numpy()
    week = df["Week_Of_Term"].to_numpy()

    logit = (
        1.35
        + df["_u"].to_numpy() + df["_v"].to_numpy()                                     # section / instructor engagement
        + np.where(df["Section_Type"].to_numpy() == "Lab", 0.90, 0.0)                   # labs are near-mandatory
        + 0.10 * (df["_level"].to_numpy() / 100 - 2.5)                                  # upper levels attend a bit better
        - 0.45 * np.log(enrolled / 40.0)                                                # big classes -> lower attendance
        + np.array([SLOT_EFFECT[h] for h in hour])
        + df["Days_of_Week"].map(DAY_EFFECT).to_numpy()
        - 0.035 * (week - 1) + 0.35 * (week == MIDTERM_WEEK) + 0.20 * (week == 1) - 0.20 * (week >= 14)
        - 0.30 * df["_type_mismatch"].to_numpy() - 0.15 * df["_eq_short"].to_numpy()    # poor fit hurts delivery
        + rng.normal(0, 0.30, n)                                                         # session-level noise
    )
    rate = 1.0 / (1.0 + np.exp(-logit))
    attendees = rng.binomial(enrolled, rate)
    guests = rng.poisson(0.02 * enrolled)
    max_people = np.floor(MAX_OCCUPANCY_FACTOR * cap).astype(int)
    true_peak = np.minimum(attendees + guests, max_people)
    measured = np.rint(true_peak * (1 + rng.normal(0, 0.03, n))).astype(int)
    measured = np.clip(measured, 0, np.floor(1.12 * cap).astype(int))
    outage = rng.random(n) < SENSOR_OUTAGE_RATE

    df["Peak_Occupancy"] = pd.Series(measured, dtype="Int64").mask(pd.Series(outage))
    pct = np.where(outage, np.nan, measured / cap * 100)
    df["Peak_Occupancy_Pct"] = np.round(pct, 2)
    df["Utilization_Status"] = [None if np.isnan(p) else status_from_ratio(p / 100) for p in pct]
    return df.drop(columns=[c for c in df.columns if c.startswith("_")])


# --------------------------------------------------------------------------------------
# 5. History features (strictly from EARLIER sessions of the same section)
# --------------------------------------------------------------------------------------
def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_day"] = df["Days_of_Week"].map({d: i for i, d in enumerate(DAYS)})
    df["_hour"] = df["Time_Slot"].str.slice(0, 2).astype(int)
    df = df.sort_values(["Section_ID", "Week_Of_Term", "_day", "_hour"]).reset_index(drop=True)
    rate = df["Peak_Occupancy"].astype("Float64").astype(float) / df["Enrolled_Students"]
    g = rate.groupby(df["Section_ID"])
    df["Prev_Mean_Occupancy_Rate"] = g.transform(lambda s: s.shift(1).expanding().mean()).round(4)
    df["Prev_Last_Occupancy_Rate"] = g.transform(lambda s: s.shift(1).ffill()).round(4)
    df["Prev_Sessions_Observed"] = (rate.notna().astype(int).groupby(df["Section_ID"])
                                    .transform(lambda s: s.shift(1).cumsum().fillna(0))).astype(int)
    df = df.sort_values(["Week_Of_Term", "_day", "_hour", "Section_ID"]).reset_index(drop=True)
    df.insert(0, "Session_ID", np.arange(1, len(df) + 1))
    return df.drop(columns=["_day", "_hour"])


COLUMN_ORDER = [
    "Session_ID", "Section_ID", "Course_ID", "Course_Name", "Section_Type", "Instructor_ID",
    "Week_Of_Term", "Days_of_Week", "Time_Slot", "Building_Name", "Room_Number", "Room_Type",
    "Room_Capacity", "Room_Equipment", "Required_Room_Type", "Required_Equipment", "Enrolled_Students",
    "Prev_Sessions_Observed", "Prev_Mean_Occupancy_Rate", "Prev_Last_Occupancy_Rate",
    "Peak_Occupancy", "Peak_Occupancy_Pct", "Utilization_Status",
]


def generate_dataset(n_sections: int = 420, term_seed: int = 42, campus_seed: int = 7, verbose: bool = False) -> pd.DataFrame:
    """Generate one academic term on a fixed campus. Different term_seed = a different, unseen term."""
    rooms = build_campus(campus_seed)
    rng = np.random.default_rng(term_seed)
    sections = build_sections(rng, n_sections)
    placed, failures = schedule_sections(rng, sections, rooms)
    if verbose:
        print(f"Campus rooms: {len(rooms)} | sections requested: {n_sections} | placed: {len(placed)} | unplaced: {failures}")
    df = add_history_features(simulate_sessions(rng, placed, rooms))
    df = df[COLUMN_ORDER]
    validate_dataset(df)
    return df


# --------------------------------------------------------------------------------------
# 6. Validation of the generated data (integrity, not model quality)
# --------------------------------------------------------------------------------------
def validate_dataset(df: pd.DataFrame) -> None:
    assert df["Session_ID"].is_unique
    assert not df.duplicated(["Building_Name", "Room_Number", "Week_Of_Term", "Days_of_Week", "Time_Slot"]).any(), "room double-booked"
    assert not df.duplicated(["Instructor_ID", "Week_Of_Term", "Days_of_Week", "Time_Slot"]).any(), "instructor double-booked"
    room_attrs = df.groupby(["Building_Name", "Room_Number"])[["Room_Type", "Room_Capacity", "Room_Equipment"]].nunique()
    assert (room_attrs == 1).all().all(), "a physical room has inconsistent attributes"
    labelled = df["Utilization_Status"].notna()
    recomputed = (df.loc[labelled, "Peak_Occupancy"].astype(float) / df.loc[labelled, "Room_Capacity"] * 100).round(2)
    assert np.allclose(recomputed, df.loc[labelled, "Peak_Occupancy_Pct"])
    assert (df.loc[labelled, "Peak_Occupancy_Pct"] <= 112.0 + 1e-9).all()
    assert df["Enrolled_Students"].min() >= 5 and df["Week_Of_Term"].between(1, N_WEEKS).all()


def describe(df: pd.DataFrame) -> None:
    lab = df[df["Utilization_Status"].notna()]
    planned = df["Enrolled_Students"] / df["Room_Capacity"] * 100
    rate = lab["Peak_Occupancy"].astype(float) / lab["Enrolled_Students"]
    print(f"Rows: {len(df):,} | sections: {df['Section_ID'].nunique()} | rooms used: "
          f"{df.groupby(['Building_Name', 'Room_Number']).ngroups} | weeks: {df['Week_Of_Term'].max()}")
    print(f"Unlabelled rows (sensor outage): {df['Utilization_Status'].isna().mean():.2%}")
    print("\nClass distribution (natural, NOT forced to be balanced):")
    print(lab["Utilization_Status"].value_counts(normalize=True).mul(100).round(1).astype(str).add(" %").to_string())
    print(f"\nPlanned utilisation % (Enrolled/Capacity): p5={planned.quantile(.05):.0f}  median={planned.median():.0f}  p95={planned.quantile(.95):.0f}")
    print(f"Sessions with enrolment > capacity: {(planned > 100).mean():.2%}")
    print(f"Sessions in a room of the wrong type: {(df['Required_Room_Type'] != df['Room_Type']).mean():.2%}")
    short = [len(parse_equipment(r) - parse_equipment(a)) > 0 for r, a in zip(df["Required_Equipment"], df["Room_Equipment"])]
    print(f"Sessions missing required equipment : {np.mean(short):.2%}")
    print(f"Mean measured attendance rate (peak/enrolled): {rate.mean():.2f}  (sd {rate.std():.2f})")
    print("\nMean peak occupancy % by start hour:")
    print(lab.groupby(lab["Time_Slot"].str[:5])["Peak_Occupancy_Pct"].mean().round(1).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic classroom-utilization dataset.")
    parser.add_argument("--sections", type=int, default=420)
    parser.add_argument("--seed", type=int, default=42, help="term seed")
    parser.add_argument("--campus-seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "classroom-asset-utilization-optimizer-dataset.csv")
    args = parser.parse_args()

    df = generate_dataset(args.sections, args.seed, args.campus_seed, verbose=True)
    describe(df)
    df.to_csv(args.out, index=False)
    print(f"\nDataset written: {args.out}  ({len(df):,} rows x {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
