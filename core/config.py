"""Central configuration: paths, feature schema, thresholds and logging."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "student_performance.csv"
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "model.joblib"
MODEL_META = MODEL_DIR / "metadata.json"
DB_FILE = ROOT / "data" / "edupredict.db"
LOG_DIR = ROOT / "logs"

PASS_MARK = 60
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

API_HOST = "127.0.0.1"
API_PORT = 8000


@dataclass(frozen=True)
class NumericFeature:
    name: str
    label: str
    min: float
    max: float
    step: float
    default: float
    unit: str = ""
    help: str = ""


@dataclass(frozen=True)
class CategoricalFeature:
    name: str
    label: str
    options: tuple[str, ...]
    default: str
    help: str = ""


NUMERIC_FEATURES: tuple[NumericFeature, ...] = (
    NumericFeature("study_hours_per_week", "Study hours / week", 0, 40, 0.5, 15, "h",
                   "Self-study hours outside class each week."),
    NumericFeature("attendance_percent", "Attendance", 40, 100, 0.5, 85, "%",
                   "Share of classes attended this term."),
    NumericFeature("previous_exam_score", "Previous exam score", 30, 100, 1, 65, "",
                   "Score in the last exam (0-100)."),
    NumericFeature("assignments_completed", "Assignments completed", 0, 10, 1, 6, "/10",
                   "Assignments submitted out of 10."),
    NumericFeature("sleep_hours", "Sleep per night", 4, 10, 0.5, 7, "h",
                   "Average hours of sleep per night."),
    NumericFeature("age", "Age", 17, 22, 1, 19, "yrs"),
)
CATEGORICAL_FEATURES: tuple[CategoricalFeature, ...] = (
    CategoricalFeature("gender", "Gender", ("Male", "Female"), "Male"),
    CategoricalFeature("parent_education", "Parent education", ("High School", "Bachelor", "Master"),
                       "High School", "Highest education level of a parent or guardian."),
    CategoricalFeature("tutoring", "Private tutoring", ("Yes", "No"), "No"),
    CategoricalFeature("internet_access", "Internet at home", ("Yes", "No"), "Yes"),
    CategoricalFeature("extracurricular", "Extracurricular activities", ("Yes", "No"), "No"),
)

NUMERIC = [f.name for f in NUMERIC_FEATURES]
CATEGORICAL = [f.name for f in CATEGORICAL_FEATURES]
FEATURES = NUMERIC + CATEGORICAL
FEATURE_SPEC = {f.name: f for f in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)}
LABELS = {f.name: f.label for f in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)}
DEFAULT_STUDENT = {f.name: f.default for f in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)}

# Features a student can actually change (used for action plans and scenarios)
ACTIONABLE = ["study_hours_per_week", "attendance_percent", "assignments_completed", "sleep_hours", "tutoring"]

RISK_BANDS = (("Low", 0.75), ("Medium", 0.40), ("High", 0.0))  # pass probability >= threshold
GRADE_BANDS = (("A", 85), ("B", 75), ("C", 65), ("D", PASS_MARK), ("F", 0))


def get_logger(name: str = "edupredict") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        LOG_DIR.mkdir(exist_ok=True)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        fh = logging.FileHandler(LOG_DIR / "edupredict.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
