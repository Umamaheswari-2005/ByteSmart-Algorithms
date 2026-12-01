"""Local request models and predictor for the Campus Life Wellness Sentinel API."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "Models" / "predictive-campus-life-wellness-sentinel-model.pkl"
CLASSES = ("Low", "Medium", "High")
CLASS_STANDING = ("Freshman", "Sophomore", "Junior", "Senior")
MAJOR_GROUP = (
    "Arts_Humanities", "Business", "Education", "Engineering", "Health",
    "Sciences", "Social_Sciences", "Other",
)
RESIDENCE_TYPE = ("On-campus", "Off-campus", "Commuter")
MAX_TERM_WEEKS = 18
MAX_HISTORY_ROWS = 17
HORIZON_WEEKS = 4
MIN_BEHAVIOUR_SIGNALS = 4


@dataclass(frozen=True)
class NumericFeature:
    key: str
    name: str
    kind: str
    lo: float
    hi: float
    description: str
    example: int | float | bool


NUMERIC_FEATURES = (
    NumericFeature("credit_hours_enrolled", "Credit_Hours_Enrolled", "int", 0, 30, "Credits enrolled this term.", 15),
    NumericFeature("cumulative_gpa", "Cumulative_GPA", "float", 0, 4, "Cumulative GPA on a 4.0 scale.", 3.2),
    NumericFeature("lms_logins", "LMS_Logins", "int", 0, 150, "Learning platform logins this week.", 18),
    NumericFeature("lms_active_days", "LMS_Active_Days", "int", 0, 7, "Days active in the learning platform.", 5),
    NumericFeature("late_night_lms_pct", "Late_Night_LMS_Pct", "float", 0, 100, "Share of LMS activity occurring late at night.", 12),
    NumericFeature("assignment_on_time_rate", "Assignment_On_Time_Rate", "float", 0, 100, "On-time assignment submission percentage.", 85),
    NumericFeature("missing_assignments_count", "Missing_Assignments_Count", "int", 0, 14, "Missing assignments this week.", 0),
    NumericFeature("avg_assessment_score_pct", "Avg_Assessment_Score_Pct", "float", 0, 100, "Average assessment score percentage.", 78),
    NumericFeature("class_attendance_pct", "Class_Attendance_Pct", "float", 0, 100, "Class attendance percentage.", 90),
    NumericFeature("campus_days_present", "Campus_Days_Present", "int", 0, 7, "Days present on campus.", 5),
    NumericFeature("library_visits", "Library_Visits", "int", 0, 40, "Library visits this week.", 3),
    NumericFeature("dining_swipes", "Dining_Swipes", "int", 0, 21, "Dining hall swipes this week.", 12),
    NumericFeature("rec_center_visits", "Rec_Center_Visits", "int", 0, 14, "Recreation center visits this week.", 2),
    NumericFeature("club_org_meetings", "Club_Org_Meetings", "int", 0, 10, "Club or organization meetings this week.", 1),
    NumericFeature("campus_events_attended", "Campus_Events_Attended", "int", 0, 10, "Campus events attended this week.", 1),
    NumericFeature("tutoring_writing_center_visits", "Tutoring_Writing_Center_Visits", "int", 0, 6, "Tutoring or writing center visits this week.", 0),
    NumericFeature("advisor_meetings_term_to_date", "Advisor_Meetings_Term_To_Date", "int", 0, 8, "Advisor meetings so far this term.", 1),
    NumericFeature("early_alerts_term_to_date", "Early_Alerts_Term_To_Date", "int", 0, 6, "Early alerts so far this term.", 0),
    NumericFeature("work_hours_per_week", "Work_Hours_Per_Week", "float", 0, 80, "Reported work hours per week.", 10),
    NumericFeature("bursar_hold", "Bursar_Hold", "bool", 0, 1, "Whether a bursar hold is recorded.", False),
)
TREND_SIGNALS = tuple(feature.key for feature in NUMERIC_FEATURES if feature.key not in {
    "credit_hours_enrolled", "cumulative_gpa", "advisor_meetings_term_to_date",
    "early_alerts_term_to_date", "bursar_hold",
})


class WeeklyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    week: int = Field(ge=1, le=MAX_TERM_WEEKS)
    class_standing: Literal["Freshman", "Sophomore", "Junior", "Senior"] | None = None
    major_group: str | None = None
    residence_type: Literal["On-campus", "Off-campus", "Commuter"] | None = None
    credit_hours_enrolled: int | None = Field(default=None, ge=0, le=30)
    cumulative_gpa: float | None = Field(default=None, ge=0, le=4)
    lms_logins: int | None = Field(default=None, ge=0, le=150)
    lms_active_days: int | None = Field(default=None, ge=0, le=7)
    late_night_lms_pct: float | None = Field(default=None, ge=0, le=100)
    assignment_on_time_rate: float | None = Field(default=None, ge=0, le=100)
    missing_assignments_count: int | None = Field(default=None, ge=0, le=14)
    avg_assessment_score_pct: float | None = Field(default=None, ge=0, le=100)
    class_attendance_pct: float | None = Field(default=None, ge=0, le=100)
    campus_days_present: int | None = Field(default=None, ge=0, le=7)
    library_visits: int | None = Field(default=None, ge=0, le=40)
    dining_swipes: int | None = Field(default=None, ge=0, le=21)
    rec_center_visits: int | None = Field(default=None, ge=0, le=14)
    club_org_meetings: int | None = Field(default=None, ge=0, le=10)
    campus_events_attended: int | None = Field(default=None, ge=0, le=10)
    tutoring_writing_center_visits: int | None = Field(default=None, ge=0, le=6)
    advisor_meetings_term_to_date: int | None = Field(default=None, ge=0, le=8)
    early_alerts_term_to_date: int | None = Field(default=None, ge=0, le=6)
    work_hours_per_week: float | None = Field(default=None, ge=0, le=80)
    bursar_hold: bool | None = None


class PredictRequest(WeeklyInput):
    student_id: str | None = None
    term: str | None = None
    history: list[WeeklyInput] = Field(default_factory=list, max_length=MAX_HISTORY_ROWS)


class BatchRequest(BaseModel):
    students: list[PredictRequest] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    student_id: str | None = None
    risk_level: Literal["Low", "Medium", "High"]
    risk_score: float
    probabilities: dict[str, float]
    recommended_action: str
    top_risk_indicators: list[str]
    data_quality: dict


class BatchResponse(BaseModel):
    count: int
    predictions: list[Prediction]


EXAMPLE_REQUEST = {
    "student_id": "student-example",
    "term": "Fall 2025",
    "week": 8,
    "class_standing": "Junior",
    "major_group": "Sciences",
    "residence_type": "On-campus",
    "lms_logins": 18,
    "lms_active_days": 5,
    "class_attendance_pct": 90,
    "assignment_on_time_rate": 85,
    "cumulative_gpa": 3.2,
}


def _feature_values(week: WeeklyInput) -> dict[str, object]:
    values = week.model_dump()
    result = {feature.name: values.get(feature.key) for feature in NUMERIC_FEATURES}
    result.update({
        "Class_Standing": values.get("class_standing"),
        "Major_Group": values.get("major_group"),
        "Residence_Type": values.get("residence_type"),
    })
    return result


class Predictor:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        with model_path.open("rb") as model_file:
            bundle = pickle.load(model_file)
        self.model = bundle["model"]
        self.classes = tuple(bundle["classes"])
        self.columns = list(bundle["columns"])
        self.thresholds = bundle["thresholds"]
        self.metrics = bundle["metrics"]
        self.metadata = bundle["metadata"]
        self.reference_stats = bundle.get("reference_stats", {})

    def predict(self, students: list[dict]) -> list[dict]:
        rows = []
        for student in students:
            current = student if isinstance(student, PredictRequest) else PredictRequest.model_validate(student)
            values = _feature_values(current)
            # Use recent history to fill gaps in the current snapshot, while retaining
            # the explicitly supplied current-week values wherever available.
            history = current.history[-4:]
            historical_values = [_feature_values(item) for item in history]
            for feature in NUMERIC_FEATURES:
                if values.get(feature.name) is None:
                    available = [row[feature.name] for row in historical_values if row.get(feature.name) is not None]
                    if available:
                        values[feature.name] = float(np.mean(available))
            values["History_Weeks_Available"] = float(len(history))
            values["Weeks_Observed_In_Term"] = float(current.week)
            rows.append(values)

        frame = pd.DataFrame(rows).reindex(columns=self.columns)
        probabilities = self.model.predict_proba(frame)
        class_index = {label: i for i, label in enumerate(self.model.classes_)}
        predictions = []
        for request, scores in zip(students, probabilities):
            high = float(scores[class_index["High"]])
            elevated = high + float(scores[class_index["Medium"]])
            level = "High" if high >= self.thresholds["high"] else (
                "Medium" if elevated >= self.thresholds["elevated"] else "Low")
            predictions.append({
                "student_id": request.student_id if isinstance(request, PredictRequest) else request.get("student_id"),
                "risk_level": level,
                "risk_score": high + 0.5 * float(scores[class_index["Medium"]]),
                "probabilities": {label: float(scores[class_index[label]]) for label in CLASSES},
                "recommended_action": {
                    "High": "Promptly review with a trained staff member and offer appropriate support.",
                    "Medium": "Consider a supportive check-in and review recent engagement changes.",
                    "Low": "Continue routine support and monitoring.",
                }[level],
                "top_risk_indicators": [],
                "data_quality": {
                    "history_weeks_used": min(len(request.history), 4) if isinstance(request, PredictRequest) else 0,
                    "missing_current_fields": [feature.key for feature in NUMERIC_FEATURES
                                               if (request.get(feature.key) if isinstance(request, dict)
                                                   else getattr(request, feature.key, None)) is None],
                    "warnings": ["Predictions are decision support and require human review."],
                },
            })
        return predictions
