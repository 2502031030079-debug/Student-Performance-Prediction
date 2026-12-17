# BUILD PROMPT — EduPredict: Student Performance Prediction System (v2, industry-grade)

You are an expert Python / machine-learning engineer working inside this IDE with full file and terminal access.
Build the complete project described below **exactly**, then run it and verify it. Work autonomously; do not stop
to ask questions. All file contents are given verbatim — create every file with exactly that content
(UTF-8, no BOM). Do not "improve", shorten or summarise any file.

## 0. Goal

An IBM college AI/ML project (topic: "ML: Student Performance Prediction System") built like a real product:

- Multi-page **Streamlit** web app with a custom design system (top navigation, KPI cards, Plotly charts):
  Dashboard, Predict (with explainable AI + action plan), Scenario Studio, Student records (SQLite + PDF reports),
  Batch upload, Analytics, Model monitoring (comparison, diagnostics, retraining), REST API page, About.
- **scikit-learn** pipelines; 4 regressors and 3 classifiers compared with an 80/20 stratified split and 5-fold CV;
  the best of each type is selected automatically and saved to a versioned model registry (`models/`).
- **FastAPI** REST API (`/health`, `/model`, `/schema`, `/predict`, `/predict/batch`, `/explain`) with Pydantic validation.
- **pytest** suite covering data, ML, database, PDF, API, every UI page and end-to-end UI flows.
- A one-click Windows launcher (`START_APP.bat`), a screenshot tool and a PDF project-report builder.

Expected results (dataset is deterministic, seed 42, 1,000 rows, 639 Pass / 361 Fail):
Ridge Regression R² ≈ 0.776, MAE ≈ 3.43, CV R² ≈ 0.808; Logistic Regression accuracy ≈ 83.5 %, ROC AUC ≈ 0.918.
The default student (study 15, attendance 85, previous 65, assignments 6, sleep 7, age 19, Male, High School,
no tutoring, internet Yes, no extracurricular) predicts **61.1, grade D, Pass, pass probability 0.6212, Medium risk**.

## 1. Environment

- Windows 10/11, Python 3.10+ (developed on 3.12). Use `python -m pip`, `python -m streamlit`, `python -m pytest`,
  `python -m uvicorn` (never bare `streamlit`/`pip`, they may not be on PATH).
- PowerShell 5.1: do not use `&&`; run commands one by one or separate with `;`.

## 2. Folder structure

Create a project folder (any name) with this layout. Folders `models/`, `data/`, `logs/` and the dataset CSV are
created automatically at runtime.

```
requirements.txt
.gitignore
pytest.ini
.streamlit/config.toml
core/__init__.py
core/config.py
core/data.py
core/ml.py
core/db.py
core/report.py
core/ui.py
app.py
views/dashboard.py
views/predict.py
views/scenarios.py
views/students.py
views/batch.py
views/analytics.py
views/model.py
views/api_docs.py
views/about.py
api.py
train.py
generate_dataset.py
tests/conftest.py
tests/test_data.py
tests/test_ml.py
tests/test_db_report.py
tests/test_api.py
tests/test_app.py
tests/test_flows.py
START_APP.bat
tools/take_screenshots.py
tools/make_report.py
README.md
```

## 3. Files

Create each file below with exactly the content shown.

### 3.1 `requirements.txt`

```text
# Core data & machine learning
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
joblib>=1.3

# Web application & charts
streamlit>=1.46
plotly>=5.20

# REST API
fastapi>=0.110
uvicorn>=0.29
requests>=2.31

# PDF reports
reportlab>=4.0

# Testing
pytest>=8.0
httpx>=0.27
```

### 3.2 `.gitignore`

```text
__pycache__/
*.pyc
.pytest_cache/
.claude/
.vscode/
logs/
data/*.db
models/model.joblib
```

### 3.3 `pytest.ini`

```ini
[pytest]
testpaths = tests
addopts = -q
filterwarnings =
    ignore::DeprecationWarning
    ignore::FutureWarning
    ignore:Using .httpx.*:Warning
```

### 3.4 `.streamlit/config.toml`

```toml
[theme]
base = "light"
primaryColor = "#4F46E5"
backgroundColor = "#F7F8FC"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#0F172A"
baseRadius = "0.75rem"
borderColor = "#E2E8F0"
showWidgetBorder = true

[theme.sidebar]
backgroundColor = "#FFFFFF"

[server]
headless = true
runOnSave = true

[browser]
gatherUsageStats = false

[client]
toolbarMode = "minimal"
```

### 3.5 `core/__init__.py`

```python
"""EduPredict core package: data, machine learning, storage, reports and UI helpers."""
__version__ = "2.0.0"
APP_NAME = "EduPredict"
```

### 3.6 `core/config.py`

```python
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
```

### 3.7 `core/data.py`

```python
"""Dataset generation, loading and validation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (CATEGORICAL_FEATURES, DATA_FILE, FEATURES, NUMERIC_FEATURES, PASS_MARK,
                     RANDOM_STATE, get_logger)

log = get_logger(__name__)


def generate_dataset(n: int = 1000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a reproducible synthetic dataset of student records.

    The final score depends on study habits, attendance, previous results and lifestyle
    factors, plus random noise. The fixed seed makes the file identical on every run.
    """
    rng = np.random.default_rng(seed)
    gender = rng.choice(["Male", "Female"], n)
    age = rng.integers(17, 23, n)
    study_hours = np.clip(rng.normal(15, 6, n), 0, 40).round(1)
    attendance = np.clip(rng.normal(82, 10, n), 40, 100).round(1)
    previous_score = np.clip(rng.normal(68, 12, n), 30, 100).round(0)
    sleep_hours = np.clip(rng.normal(7, 1.2, n), 4, 10).round(1)
    assignments = rng.integers(0, 11, n)
    tutoring = rng.choice(["Yes", "No"], n, p=[0.3, 0.7])
    internet = rng.choice(["Yes", "No"], n, p=[0.85, 0.15])
    extracurricular = rng.choice(["Yes", "No"], n, p=[0.45, 0.55])
    parent_edu = rng.choice(["High School", "Bachelor", "Master"], n, p=[0.45, 0.4, 0.15])
    parent_bonus = pd.Series(parent_edu).map({"High School": 0, "Bachelor": 2, "Master": 3.5}).to_numpy()

    score = (
        -3
        + 0.9 * study_hours
        + 0.25 * attendance
        + 0.35 * previous_score
        + 1.2 * assignments
        - 1.5 * np.abs(sleep_hours - 7.5)
        + np.where(tutoring == "Yes", 4, 0)
        + np.where(internet == "Yes", 2, 0)
        + np.where(extracurricular == "Yes", 1, 0)
        + parent_bonus
        + rng.normal(0, 4, n)
    )
    final_score = np.clip(score, 0, 100).round(1)
    return pd.DataFrame({
        "gender": gender, "age": age, "study_hours_per_week": study_hours,
        "attendance_percent": attendance, "previous_exam_score": previous_score,
        "sleep_hours": sleep_hours, "assignments_completed": assignments, "tutoring": tutoring,
        "internet_access": internet, "extracurricular": extracurricular,
        "parent_education": parent_edu, "final_score": final_score,
        "result": np.where(final_score >= PASS_MARK, "Pass", "Fail"),
    })


def load_dataset() -> pd.DataFrame:
    """Load the dataset, generating it first if the CSV does not exist."""
    if not DATA_FILE.exists():
        log.info("Dataset not found, generating %s", DATA_FILE.name)
        generate_dataset().to_csv(DATA_FILE, index=False)
    return pd.read_csv(DATA_FILE)


def validate_students(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Check uploaded student rows against the feature schema.

    Returns the cleaned frame (only valid rows, numeric values clipped to the allowed range)
    and a list of human-readable problems.
    """
    problems: list[str] = []
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return df.iloc[0:0], [f"Missing required columns: {', '.join(missing)}"]

    clean = df.copy()
    bad_rows = pd.Series(False, index=clean.index)
    for f in NUMERIC_FEATURES:
        values = pd.to_numeric(clean[f.name], errors="coerce")
        nan = values.isna()
        if nan.any():
            problems.append(f"{int(nan.sum())} row(s) have a non-numeric '{f.name}'")
            bad_rows |= nan
        out = (values < f.min) | (values > f.max)
        if out.any():
            problems.append(f"{int(out.sum())} row(s) had '{f.name}' outside {f.min:g}-{f.max:g}; values were clipped")
        clean[f.name] = values.clip(f.min, f.max)
    for f in CATEGORICAL_FEATURES:
        values = clean[f.name].astype(str).str.strip()
        lookup = {o.lower(): o for o in f.options}
        mapped = values.str.lower().map(lookup)
        invalid = mapped.isna()
        if invalid.any():
            problems.append(f"{int(invalid.sum())} row(s) have an invalid '{f.name}' (allowed: {', '.join(f.options)})")
            bad_rows |= invalid
        clean[f.name] = mapped
    if bad_rows.any():
        problems.append(f"{int(bad_rows.sum())} invalid row(s) were skipped")
    return clean.loc[~bad_rows].reset_index(drop=True), problems
```

### 3.8 `core/ml.py`

```python
"""Machine-learning engine: training, model registry, prediction and explainability.

Pipeline
--------
* Preprocessing: StandardScaler (numeric) + OneHotEncoder (categorical) in a ColumnTransformer.
* Regression (final score 0-100): Linear, Ridge, Random Forest, Gradient Boosting.
* Classification (Pass / Fail): Logistic Regression, Random Forest, Gradient Boosting.
* Evaluation: stratified 80/20 hold-out split + 5-fold cross-validation.
* Selection: best hold-out R^2 (regression) and best accuracy (classification).
* Explainability: exact additive contributions of the linear score model
  (prediction = baseline + sum of per-feature contributions).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import __version__
from .config import (ACTIONABLE, CATEGORICAL, CV_FOLDS, DATA_FILE, FEATURE_SPEC, FEATURES,
                     GRADE_BANDS, LABELS, MODEL_DIR, MODEL_FILE, MODEL_META, NUMERIC, PASS_MARK,
                     RANDOM_STATE, RISK_BANDS, TEST_SIZE, get_logger)
from .data import load_dataset

log = get_logger(__name__)


# --------------------------------------------------------------------------- building blocks
def make_pipeline(estimator) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def _base_feature(transformed_name: str) -> str:
    col = transformed_name.split("__", 1)[1]
    return next((c for c in CATEGORICAL if col.startswith(c + "_")), col)


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def grade_for(score: float) -> str:
    return next(g for g, cut in GRADE_BANDS if score >= cut)


def risk_for(pass_probability: float) -> str:
    return next(r for r, cut in RISK_BANDS if pass_probability >= cut)


def grouped_importance(pipeline: Pipeline) -> pd.Series:
    names = pipeline.named_steps["prep"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    raw = model.feature_importances_ if hasattr(model, "feature_importances_") else np.abs(model.coef_).ravel()
    imp = pd.Series(raw, index=[_base_feature(n) for n in names]).groupby(level=0).sum()
    return (imp / imp.sum()).sort_values(ascending=False)


REGRESSORS = {
    "Ridge Regression": lambda: Ridge(alpha=1.0),
    "Linear Regression": LinearRegression,
    "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=RANDOM_STATE),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
}
CLASSIFIERS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=RANDOM_STATE),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
}


# --------------------------------------------------------------------------- training
def train(df: pd.DataFrame | None = None) -> dict:
    """Train, evaluate and select models. Returns a model bundle (dict)."""
    df = load_dataset() if df is None else df
    started = datetime.now(timezone.utc)
    X, y_score, y_result = df[FEATURES], df["final_score"], df["result"]
    X_tr, X_te, ys_tr, ys_te, yr_tr, yr_te = train_test_split(
        X, y_score, y_result, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_result)
    folds = list(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X, y_result))

    reg_rows, reg_fitted = [], {}
    for name, factory in REGRESSORS.items():
        pipe = make_pipeline(factory()).fit(X_tr, ys_tr)
        pred = pipe.predict(X_te)
        cv = cross_val_score(make_pipeline(factory()), X, y_score, cv=folds, scoring="r2")
        reg_fitted[name] = (pipe, pred)
        reg_rows.append({"Model": name, "R²": r2_score(ys_te, pred), "MAE": mean_absolute_error(ys_te, pred),
                         "RMSE": float(np.sqrt(np.mean((ys_te - pred) ** 2))),
                         "CV R²": cv.mean(), "CV R² std": cv.std()})
    reg_table = pd.DataFrame(reg_rows).sort_values(["R²", "CV R²"], ascending=False, kind="stable").reset_index(drop=True)
    best_reg = reg_table.loc[0, "Model"]
    regressor, reg_pred = reg_fitted[best_reg]

    cls_rows, cls_fitted = [], {}
    for name, factory in CLASSIFIERS.items():
        pipe = make_pipeline(factory()).fit(X_tr, yr_tr)
        pred = pipe.predict(X_te)
        proba = pipe.predict_proba(X_te)[:, list(pipe.classes_).index("Pass")]
        cv = cross_val_score(make_pipeline(factory()), X, y_result, cv=folds, scoring="accuracy")
        cls_fitted[name] = (pipe, pred, proba)
        cls_rows.append({"Model": name, "Accuracy": accuracy_score(yr_te, pred),
                         "Precision (Fail)": precision_score(yr_te, pred, pos_label="Fail"),
                         "Recall (Fail)": recall_score(yr_te, pred, pos_label="Fail"),
                         "F1 (Fail)": f1_score(yr_te, pred, pos_label="Fail"),
                         "ROC AUC": roc_auc_score((yr_te == "Pass").astype(int), proba),
                         "CV accuracy": cv.mean()})
    cls_table = pd.DataFrame(cls_rows).sort_values(["Accuracy", "ROC AUC"], ascending=False, kind="stable").reset_index(drop=True)
    best_cls = cls_table.loc[0, "Model"]
    classifier, cls_pred, cls_proba = cls_fitted[best_cls]
    fpr, tpr, _ = roc_curve((yr_te == "Pass").astype(int), cls_proba)

    # Explainer: the best regressor if it is linear (exact), otherwise the linear model.
    explainer = regressor if hasattr(regressor.named_steps["model"], "coef_") else reg_fitted["Linear Regression"][0]
    x_mean = _dense(explainer.named_steps["prep"].transform(X_tr)).mean(axis=0)
    baseline = float(explainer.named_steps["model"].intercept_ + x_mean @ explainer.named_steps["model"].coef_)

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    bundle = {
        "regressor": regressor, "classifier": classifier, "explainer": explainer,
        "explainer_mean": x_mean, "baseline": baseline,
        "best_reg": best_reg, "best_cls": best_cls, "reg_table": reg_table, "cls_table": cls_table,
        "confusion": confusion_matrix(yr_te, cls_pred, labels=["Pass", "Fail"]),
        "importance": grouped_importance(reg_fitted["Random Forest"][0]),
        "roc": (fpr, tpr),
        "test_actual": ys_te.to_numpy(), "test_pred": reg_pred, "test_result": yr_te.to_numpy(),
        "test_proba": cls_proba, "n_train": len(X_tr), "n_test": len(X_te),
        "class_average": float(ys_tr.mean()),
        "meta": {
            "app_version": __version__, "trained_at": started.isoformat(timespec="seconds"),
            "training_seconds": round(elapsed, 1), "rows": len(df),
            "data_sha256": hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values).hexdigest()[:16],
            "sklearn_version": sklearn.__version__, "best_regressor": best_reg, "best_classifier": best_cls,
            "r2": round(float(reg_table.loc[0, "R²"]), 4), "mae": round(float(reg_table.loc[0, "MAE"]), 3),
            "cv_r2": round(float(reg_table.loc[0, "CV R²"]), 4),
            "accuracy": round(float(cls_table.loc[0, "Accuracy"]), 4),
            "roc_auc": round(float(cls_table.loc[0, "ROC AUC"]), 4),
        },
    }
    log.info("Trained models in %.1fs: %s (R2 %.3f), %s (acc %.3f)", elapsed, best_reg,
             bundle["meta"]["r2"], best_cls, bundle["meta"]["accuracy"])
    return bundle


# --------------------------------------------------------------------------- registry
def save_bundle(bundle: dict) -> dict:
    """Save the bundle and metadata; version number increases on every save."""
    MODEL_DIR.mkdir(exist_ok=True)
    version = 1
    if MODEL_META.exists():
        try:
            version = json.loads(MODEL_META.read_text())["version"] + 1
        except Exception:
            pass
    bundle["meta"]["version"] = version
    joblib.dump(bundle, MODEL_FILE)
    MODEL_META.write_text(json.dumps(bundle["meta"], indent=2))
    log.info("Saved model registry version %s", version)
    return bundle["meta"]


def load_bundle(retrain_if_missing: bool = True) -> dict:
    """Load the saved model bundle, training a new one if none (or an incompatible one) exists."""
    try:
        bundle = joblib.load(MODEL_FILE)
        if bundle.get("meta", {}).get("sklearn_version") != sklearn.__version__:
            raise ValueError("scikit-learn version changed")
        return bundle
    except Exception as exc:  # missing, corrupt or incompatible
        if not retrain_if_missing:
            raise
        log.info("Model registry not usable (%s); training a new model", exc)
        bundle = train()
        save_bundle(bundle)
        return bundle


# --------------------------------------------------------------------------- inference
def _frame(students) -> pd.DataFrame:
    if isinstance(students, dict):
        students = pd.DataFrame([students])
    return students[FEATURES]


def predict(bundle: dict, students) -> pd.DataFrame:
    """Score, grade, result, pass probability and risk for one (dict) or many (DataFrame) students."""
    X = _frame(students)
    scores = np.clip(bundle["regressor"].predict(X), 0, 100)
    cls = bundle["classifier"]
    proba = cls.predict_proba(X)[:, list(cls.classes_).index("Pass")]
    out = pd.DataFrame({
        "predicted_score": scores.round(1),
        "predicted_grade": [grade_for(s) for s in scores],
        "predicted_result": cls.predict(X),
        "pass_probability": proba.round(4),
        "risk_level": [risk_for(p) for p in proba],
    }, index=X.index)
    return out


def predict_one(bundle: dict, student: dict) -> dict:
    return predict(bundle, student).iloc[0].to_dict()


def explain(bundle: dict, student: dict) -> pd.Series:
    """Exact additive contribution (in marks) of each feature vs. the average student.

    baseline + contributions.sum() == linear model prediction.
    """
    pipe = bundle["explainer"]
    x = _dense(pipe.named_steps["prep"].transform(_frame(student)))[0]
    contrib = (x - bundle["explainer_mean"]) * pipe.named_steps["model"].coef_
    names = [_base_feature(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    s = pd.Series(contrib, index=names).groupby(level=0).sum()
    return s.reindex(s.abs().sort_values(ascending=False).index)


def what_if(bundle: dict, student: dict, feature: str, values) -> pd.DataFrame:
    rows = pd.DataFrame([student] * len(values))
    rows[feature] = list(values)
    res = predict(bundle, rows)
    return pd.DataFrame({feature: list(values), "score": res["predicted_score"].to_numpy(),
                         "pass_probability": res["pass_probability"].to_numpy()})


def sensitivity(bundle: dict, student: dict, span: float = 0.15) -> pd.DataFrame:
    """Score change when each numeric feature moves down / up by `span` of its range."""
    base = predict_one(bundle, student)["predicted_score"]
    rows = []
    for name in NUMERIC:
        f = FEATURE_SPEC[name]
        delta = (f.max - f.min) * span
        lo = dict(student, **{name: max(f.min, student[name] - delta)})
        hi = dict(student, **{name: min(f.max, student[name] + delta)})
        rows.append({"feature": name, "label": LABELS[name],
                     "down": predict_one(bundle, lo)["predicted_score"] - base,
                     "up": predict_one(bundle, hi)["predicted_score"] - base})
    out = pd.DataFrame(rows)
    out["swing"] = out["up"].abs() + out["down"].abs()
    return out.sort_values("swing").reset_index(drop=True)


TARGETS = {
    "study_hours_per_week": (18, "Study at least {v:g} hours a week"),
    "attendance_percent": (90, "Raise attendance to {v:g}%"),
    "assignments_completed": (10, "Complete all {v:g} assignments"),
    "sleep_hours": (7.5, "Sleep about {v:g} hours a night"),
    "tutoring": ("Yes", "Join tutoring or a study group"),
}


def action_plan(bundle: dict, student: dict) -> tuple[pd.DataFrame, dict]:
    """Concrete improvement actions ranked by the score gain the model predicts.

    Returns (actions table, prediction if all actions are applied).
    """
    base = predict_one(bundle, student)
    rows, improved = [], dict(student)
    for name in ACTIONABLE:
        target, text = TARGETS[name]
        current = student[name]
        if name == "sleep_hours":
            if abs(current - target) <= 0.5:
                continue
        elif name == "tutoring":
            if current == target:
                continue
        elif current >= target:
            continue
        changed = predict_one(bundle, dict(student, **{name: target}))
        gain = changed["predicted_score"] - base["predicted_score"]
        if gain < 0.3:
            continue
        rows.append({"feature": name, "action": text.format(v=target), "from": current, "to": target,
                     "score_gain": round(gain, 1),
                     "probability_gain": round(changed["pass_probability"] - base["pass_probability"], 3)})
        improved[name] = target
    table = pd.DataFrame(rows, columns=["feature", "action", "from", "to", "score_gain", "probability_gain"])
    table = table.sort_values("score_gain", ascending=False).reset_index(drop=True)
    return table, predict_one(bundle, improved)


def model_summary(bundle: dict) -> dict:
    return dict(bundle["meta"], n_train=bundle["n_train"], n_test=bundle["n_test"], pass_mark=PASS_MARK,
                features=FEATURES)


if __name__ == "__main__":  # python -m core.ml
    b = train()
    meta = save_bundle(b)
    print(json.dumps(meta, indent=2))
    print(DATA_FILE)
```

### 3.9 `core/db.py`

```python
"""SQLite storage for student records and their prediction history."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

from .config import DB_FILE, FEATURES, get_logger

log = get_logger(__name__)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_code TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    class_group TEXT DEFAULT '',
    {", ".join(f"{f} {'REAL' if f not in ('gender','parent_education','tutoring','internet_access','extracurricular') else 'TEXT'}" for f in FEATURES)},
    predicted_score REAL, predicted_grade TEXT, predicted_result TEXT,
    pass_probability REAL, risk_level TEXT,
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prediction_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_code TEXT,
    predicted_score REAL, pass_probability REAL, risk_level TEXT,
    source TEXT, model_version INTEGER, created_at TEXT NOT NULL
);
"""

RESULT_COLS = ["predicted_score", "predicted_grade", "predicted_result", "pass_probability", "risk_level"]


@contextmanager
def connect():
    DB_FILE.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_FILE)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    with connect() as con:
        con.executescript(SCHEMA)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def next_code() -> str:
    with connect() as con:
        row = con.execute("SELECT MAX(id) AS m FROM students").fetchone()
    return f"STU-{1001 + (row['m'] or 0)}"


def upsert_student(code: str, name: str, features: dict, result: dict, class_group: str = "",
                   notes: str = "", source: str = "app", model_version: int | None = None) -> None:
    """Insert a student or update the existing record with the same code, and log the prediction."""
    def plain(v):
        return v.item() if hasattr(v, "item") else v

    values = {**{f: plain(features[f]) for f in FEATURES}, **{c: plain(result[c]) for c in RESULT_COLS}}
    result = {c: values[c] for c in RESULT_COLS}
    now = _now()
    with connect() as con:
        exists = con.execute("SELECT 1 FROM students WHERE student_code = ?", (code,)).fetchone()
        if exists:
            sets = ", ".join(f"{k} = ?" for k in values)
            con.execute(f"UPDATE students SET name = ?, class_group = ?, notes = ?, {sets}, updated_at = ? "
                        "WHERE student_code = ?", (name, class_group, notes, *values.values(), now, code))
        else:
            cols = ", ".join(values)
            marks = ", ".join("?" for _ in values)
            con.execute(f"INSERT INTO students (student_code, name, class_group, notes, {cols}, created_at, updated_at) "
                        f"VALUES (?, ?, ?, ?, {marks}, ?, ?)", (code, name, class_group, notes, *values.values(), now, now))
        con.execute("INSERT INTO prediction_log (student_code, predicted_score, pass_probability, risk_level, source, "
                    "model_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (code, result["predicted_score"], result["pass_probability"], result["risk_level"], source,
                     model_version, now))
    log.info("Saved student %s (%s)", code, source)


def list_students() -> pd.DataFrame:
    with connect() as con:
        return pd.read_sql_query("SELECT * FROM students ORDER BY updated_at DESC, id DESC", con)


def get_student(code: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM students WHERE student_code = ?", (code,)).fetchone()
    return dict(row) if row else None


def delete_student(code: str) -> None:
    with connect() as con:
        con.execute("DELETE FROM students WHERE student_code = ?", (code,))
    log.info("Deleted student %s", code)


def history(code: str | None = None, limit: int = 200) -> pd.DataFrame:
    q, args = "SELECT * FROM prediction_log", ()
    if code:
        q, args = q + " WHERE student_code = ?", (code,)
    with connect() as con:
        return pd.read_sql_query(q + " ORDER BY id DESC LIMIT ?", con, params=(*args, limit))


def count_students() -> int:
    with connect() as con:
        return con.execute("SELECT COUNT(*) FROM students").fetchone()[0]


DEMO_NAMES = ["Aarav Shah", "Diya Patel", "Rohan Mehta", "Ananya Iyer", "Kabir Singh", "Isha Nair", "Vivaan Rao",
              "Meera Joshi", "Arjun Desai", "Sara Khan", "Aditya Kumar", "Priya Menon", "Dev Malhotra", "Riya Gupta",
              "Karan Verma", "Neha Reddy", "Yash Agarwal", "Tara Bose", "Nikhil Jain", "Pooja Pillai", "Ishaan Chopra",
              "Kavya Das", "Rahul Sinha", "Zara Ali", "Manav Bhatt", "Sneha Kulkarni", "Aryan Kapoor", "Nisha Saxena",
              "Om Trivedi", "Leela Fernandes"]


def seed_demo(bundle: dict, df: pd.DataFrame, n: int = 30) -> int:
    """Fill an empty database with fictional demo students so the dashboard is not empty."""
    init_db()
    if count_students():
        return 0
    from .ml import predict  # local import to avoid a cycle
    sample = df.sample(n, random_state=7).reset_index(drop=True)
    preds = predict(bundle, sample)
    groups = ["CS-A", "CS-B", "IT-A"]
    for i, row in sample.iterrows():
        upsert_student(f"STU-{1001 + i}", DEMO_NAMES[i % len(DEMO_NAMES)], row[FEATURES].to_dict(),
                       preds.iloc[i].to_dict(), class_group=groups[i % 3], source="demo",
                       model_version=bundle["meta"].get("version"))
    log.info("Seeded %s demo students", n)
    return n
```

### 3.10 `core/report.py`

```python
"""Per-student PDF progress report (ReportLab)."""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import APP_NAME
from .config import FEATURE_SPEC, FEATURES, LABELS, PASS_MARK

INDIGO = colors.HexColor("#4F46E5")
GREEN = colors.HexColor("#10B981")
RED = colors.HexColor("#EF4444")
AMBER = colors.HexColor("#F59E0B")
GREY = colors.HexColor("#6B7280")
RISK_COLOR = {"Low": GREEN, "Medium": AMBER, "High": RED}


def pct(p: float) -> str:
    return "<1%" if p < 0.01 else ">99%" if p > 0.99 else f"{p:.0%}"


def _fmt(name: str, value) -> str:
    spec = FEATURE_SPEC[name]
    if hasattr(spec, "unit"):
        return f"{float(value):g}{spec.unit if spec.unit in ('%', 'h', '/10') else (' ' + spec.unit if spec.unit else '')}"
    return str(value)


def _contribution_chart(contrib: pd.Series, width: float = 16 * cm) -> Drawing:
    top = contrib.head(8)
    row_h, label_w = 18, 150
    height = row_h * len(top) + 20
    d = Drawing(width, height)
    max_abs = max(float(top.abs().max()), 0.5)
    plot_w = width - label_w - 90
    zero_x = label_w + 45 + plot_w / 2
    d.add(Line(zero_x, 0, zero_x, height - 10, strokeColor=GREY, strokeWidth=0.5))
    for i, (name, v) in enumerate(top.items()):
        y = height - 20 - i * row_h
        bar_w = (abs(v) / max_abs) * (plot_w / 2)
        x = zero_x if v >= 0 else zero_x - bar_w
        d.add(Rect(x, y, bar_w, row_h - 6, fillColor=GREEN if v >= 0 else RED, strokeColor=None))
        d.add(String(label_w - 6, y + 3, LABELS[name], fontSize=8, textAnchor="end", fillColor=colors.black))
        tx = zero_x + bar_w + 4 if v >= 0 else zero_x - bar_w - 4
        d.add(String(tx, y + 3, f"{v:+.1f}", fontSize=8, textAnchor="start" if v >= 0 else "end", fillColor=GREY))
    return d


def student_report(name: str, code: str, features: dict, result: dict, contrib: pd.Series,
                   plan: pd.DataFrame, improved: dict, model_meta: dict) -> bytes:
    """Build a one-to-two page PDF report and return it as bytes."""
    buf = io.BytesIO()
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=INDIGO, fontSize=20, alignment=0, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=INDIGO, fontSize=12.5, spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=GREY)
    W = A4[0] - 4 * cm

    story = [Paragraph(f"{APP_NAME} · Student Performance Report", h1),
             Paragraph(f"Generated {datetime.now():%d %b %Y, %H:%M} · model v{model_meta.get('version', '-')} "
                       f"({model_meta.get('best_regressor')}, {model_meta.get('best_classifier')})", small),
             Spacer(1, 10)]

    risk = result["risk_level"]
    summary = Table([
        ["Student", "Student ID", "Predicted score", "Grade", "Result", "Pass probability", "Risk"],
        [name, code, f"{result['predicted_score']:.1f} / 100", result["predicted_grade"], result["predicted_result"],
         pct(result['pass_probability']), risk],
    ], colWidths=[3.2 * cm, 2.2 * cm, 2.6 * cm, 1.4 * cm, 1.6 * cm, 2.6 * cm, W - 13.6 * cm])
    summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INDIGO), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"), ("FONTSIZE", (0, 1), (-1, 1), 10),
        ("TEXTCOLOR", (4, 1), (4, 1), GREEN if result["predicted_result"] == "Pass" else RED),
        ("TEXTCOLOR", (6, 1), (6, 1), RISK_COLOR[risk]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [summary, Spacer(1, 6),
              Paragraph(f"Pass mark is {PASS_MARK}. Risk: Low = pass probability 75% or more, Medium = 40-75%, "
                        "High = below 40%.", small)]

    story.append(Paragraph("Student profile", h2))
    rows = [["Factor", "Value", "Factor", "Value"]]
    pairs = [(LABELS[f], _fmt(f, features[f])) for f in FEATURES]
    for i in range(0, len(pairs), 2):
        a = pairs[i]
        b = pairs[i + 1] if i + 1 < len(pairs) else ("", "")
        rows.append([a[0], a[1], b[0], b[1]])
    prof = Table(rows, colWidths=[4.5 * cm, 3.5 * cm, 4.5 * cm, W - 12.5 * cm])
    prof.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2FF")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#E5E7EB")),
    ]))
    story.append(prof)

    story.append(Paragraph("Why this prediction?", h2))
    story.append(Paragraph("Marks each factor adds (green) or removes (red) compared with an average student.", small))
    story += [Spacer(1, 4), _contribution_chart(contrib, W)]

    story.append(Paragraph("Recommended action plan", h2))
    if plan.empty:
        story.append(Paragraph("No major changes needed: this student's habits are already strong.", body))
    else:
        rows = [["#", "Action", "Expected score gain", "Pass probability gain"]]
        for i, r in plan.iterrows():
            rows.append([str(i + 1), r["action"], f"+{r['score_gain']:.1f} marks", f"{r['probability_gain']:+.0%}"])
        t = Table(rows, colWidths=[0.8 * cm, 8 * cm, 3.6 * cm, W - 12.4 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), INDIGO), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F3FF")]),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#E5E7EB")),
        ]))
        story += [t, Spacer(1, 6),
                  Paragraph(f"<b>If all actions are followed:</b> predicted score {improved['predicted_score']:.1f} "
                            f"(grade {improved['predicted_grade']}), pass probability {pct(improved['pass_probability'])}, "
                            f"risk {improved['risk_level']}.", body)]

    story += [Spacer(1, 14), Paragraph(
        "This report is produced by a machine-learning model trained on a synthetic dataset for educational "
        "purposes. Predictions are estimates that support, not replace, a teacher's professional judgement.", small)]

    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.6 * cm, title=f"Report {code}").build(story)
    return buf.getvalue()
```

### 3.11 `core/ui.py`

```python
"""Streamlit UI layer: cached resources, design system (CSS) and reusable components."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st

from . import APP_NAME, __version__
from .config import API_HOST, API_PORT, CATEGORICAL_FEATURES, DEFAULT_STUDENT, NUMERIC_FEATURES
from .data import load_dataset
from .db import init_db, seed_demo
from .ml import load_bundle

# --------------------------------------------------------------------------- palette & plotly theme
INDIGO, VIOLET, GREEN, RED, AMBER, SLATE = "#4F46E5", "#7C3AED", "#10B981", "#EF4444", "#F59E0B", "#64748B"
RISK_COLORS = {"Low": GREEN, "Medium": AMBER, "High": RED}
RESULT_COLORS = {"Pass": GREEN, "Fail": RED}

_tpl = go.layout.Template(pio.templates["plotly_white"])
_tpl.layout.font = dict(family="Inter, Segoe UI, sans-serif", size=13, color="#0F172A")
_tpl.layout.title = dict(font=dict(size=15, color="#0F172A"), x=0.01, xanchor="left", xref="paper",
                         yref="container", y=0.97, yanchor="top")
_tpl.layout.colorway = [INDIGO, GREEN, AMBER, RED, VIOLET, "#06B6D4", "#EC4899"]
_tpl.layout.paper_bgcolor = "rgba(0,0,0,0)"
_tpl.layout.plot_bgcolor = "rgba(0,0,0,0)"
_tpl.layout.margin = dict(l=10, r=10, t=78, b=10)
_tpl.layout.hoverlabel = dict(bgcolor="white", font_size=12, bordercolor="#E2E8F0")
_tpl.layout.legend = dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text="",
                          font=dict(size=12))
_tpl.layout.xaxis = dict(gridcolor="#EEF2F7", zerolinecolor="#E2E8F0")
_tpl.layout.yaxis = dict(gridcolor="#EEF2F7", zerolinecolor="#E2E8F0")
pio.templates["edupredict"] = _tpl
pio.templates.default = "edupredict"
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def chart(fig, height: int | None = None):
    fig.update_layout(legend_title_text="")
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)


# --------------------------------------------------------------------------- cached resources
@st.cache_data(show_spinner=False)
def get_data():
    return load_dataset()


@st.cache_resource(show_spinner="Loading machine-learning models...")
def get_bundle():
    bundle = load_bundle()
    init_db()
    seed_demo(bundle, get_data())
    return bundle


def reload_bundle():
    get_bundle.clear()
    return get_bundle()


@st.cache_data(ttl=10, show_spinner=False)
def api_status() -> dict | None:
    try:
        r = requests.get(f"http://{API_HOST}:{API_PORT}/health", timeout=0.6)
        return r.json() if r.ok else None
    except Exception:
        return None


# --------------------------------------------------------------------------- css
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
.block-container {padding-top: 4.2rem !important; padding-bottom: 3rem; max-width: 1380px;}
h1, h2, h3 {letter-spacing: -0.02em;}
[data-testid="stHeader"] {background: rgba(255,255,255,.85); backdrop-filter: blur(8px);
  border-bottom: 1px solid #E2E8F0;}

/* page header */
.ph {display:flex; align-items:center; justify-content:space-between; gap:1rem; margin: .2rem 0 1.1rem;}
.ph-left {display:flex; align-items:center; gap:.9rem;}
.ph-icon {width:46px; height:46px; border-radius:12px; display:flex; align-items:center; justify-content:center;
  font-size:1.45rem; background: linear-gradient(135deg,#EEF2FF,#F5F3FF); border:1px solid #E0E7FF;}
.ph h1 {font-size:1.65rem; font-weight:800; margin:0; padding:0; color:#0F172A; line-height:1.2;}
.ph p {margin:.15rem 0 0; color:#64748B; font-size:.95rem;}

/* hero */
.hero {position:relative; overflow:hidden; border-radius:20px; padding:1.8rem 2rem; color:#fff;
  background: radial-gradient(1200px 300px at 85% -20%, rgba(255,255,255,.18), transparent),
              linear-gradient(120deg,#312E81 0%,#4F46E5 50%,#7C3AED 100%);
  box-shadow: 0 18px 40px -18px rgba(79,70,229,.55); margin-bottom: 1.2rem;}
.hero h1 {color:#fff; font-size:2rem; font-weight:800; margin:0;}
.hero p {color:#E0E7FF; margin:.4rem 0 0; font-size:1.02rem; max-width: 760px;}
.hero .chips {margin-top:1rem; display:flex; gap:.5rem; flex-wrap:wrap;}
.chip {background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.22); padding:.28rem .75rem;
  border-radius:999px; font-size:.8rem; font-weight:500; color:#fff;}

/* KPI cards */
.kpi {background:#fff; border:1px solid #E2E8F0; border-radius:16px; padding:1rem 1.15rem;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -12px rgba(15,23,42,.10); height:100%;
  transition: transform .15s ease, box-shadow .15s ease;}
.kpi:hover {transform: translateY(-2px); box-shadow: 0 1px 2px rgba(15,23,42,.05), 0 14px 30px -14px rgba(79,70,229,.30);}
.kpi-top {display:flex; align-items:center; justify-content:space-between;}
.kpi-label {color:#64748B; font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em;}
.kpi-icon {width:32px; height:32px; border-radius:9px; display:flex; align-items:center; justify-content:center; font-size:1rem;}
.kpi-value {font-size:1.85rem; font-weight:800; color:#0F172A; margin-top:.35rem; line-height:1.15;}
.kpi-sub {color:#64748B; font-size:.82rem; margin-top:.2rem;}
.kpi.compact {padding:.85rem .95rem;}
.kpi.compact .kpi-icon {display:none;}
.kpi.compact .kpi-label, .kpi.compact .kpi-sub {white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.kpi.compact .kpi-value {font-size:1.6rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.tone-indigo .kpi-icon {background:#EEF2FF;} .tone-green .kpi-icon {background:#ECFDF5;}
.tone-red .kpi-icon {background:#FEF2F2;} .tone-amber .kpi-icon {background:#FFFBEB;}
.tone-green .kpi-value {color:#059669;} .tone-red .kpi-value {color:#DC2626;} .tone-amber .kpi-value {color:#D97706;}

/* pills & badges */
.pill {display:inline-flex; align-items:center; gap:.35rem; padding:.18rem .65rem; border-radius:999px;
  font-size:.78rem; font-weight:600;}
.pill-Low, .pill-Pass {background:#ECFDF5; color:#047857;} .pill-Medium {background:#FFFBEB; color:#B45309;}
.pill-High, .pill-Fail {background:#FEF2F2; color:#B91C1C;} .pill-neutral {background:#F1F5F9; color:#334155;}
.dot {width:7px; height:7px; border-radius:50%; display:inline-block;}

/* section title */
.sec {font-size:1.05rem; font-weight:700; color:#0F172A; margin: .2rem 0 .6rem; display:flex; align-items:center; gap:.45rem;}
.muted {color:#64748B; font-size:.88rem;}

/* action items */
.action {display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.75rem .95rem;
  border:1px solid #E2E8F0; border-radius:12px; margin-bottom:.5rem; background:#fff;}
.action:hover {border-color:#C7D2FE; background:#FAFAFF;}
.action .n {width:26px; height:26px; border-radius:8px; background:#EEF2FF; color:#4338CA; font-weight:700;
  display:flex; align-items:center; justify-content:center; font-size:.85rem; flex-shrink:0;}
.action .t {flex:1; font-weight:500; color:#0F172A;}
.action .g {font-weight:700; color:#059669; white-space:nowrap;}
.action .p {color:#64748B; font-size:.82rem; white-space:nowrap;}

/* callouts */
.callout {border-radius:12px; padding:.85rem 1rem; border:1px solid; font-size:.95rem;}
.callout.ok {background:#ECFDF5; border-color:#A7F3D0; color:#065F46;}
.callout.bad {background:#FEF2F2; border-color:#FECACA; color:#991B1B;}
.callout.info {background:#EEF2FF; border-color:#C7D2FE; color:#3730A3;}

/* status rows */
.status {display:flex; align-items:center; gap:.5rem; font-size:.85rem; color:#334155; padding:.2rem 0;}

/* containers */
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px !important;}
div[data-testid="stForm"] {border-radius:16px; background:#fff;}
[data-testid="stSidebar"] {border-right: 1px solid #E2E8F0;}
[data-testid="stMetricValue"] {font-weight:800;}
.stDownloadButton button, .stButton button {font-weight:600; border-radius:10px;}
footer {visibility:hidden;}
.foot {color:#94A3B8; font-size:.8rem; text-align:center; margin-top:2.5rem;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- components
def esc(x) -> str:
    return html.escape(str(x))


def page_header(icon: str, title: str, subtitle: str = ""):
    st.markdown(f'<div class="ph"><div class="ph-left"><div class="ph-icon">{icon}</div><div>'
                f'<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div></div></div>', unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "", icon: str = "", tone: str = "indigo", compact: bool = False) -> str:
    return (f'<div class="kpi tone-{tone}{" compact" if compact else ""}"><div class="kpi-top"><span class="kpi-label">{esc(label)}</span>'
            f'<span class="kpi-icon">{icon}</span></div><div class="kpi-value">{esc(value)}</div>'
            f'<div class="kpi-sub">{sub}</div></div>')


def kpi_row(items: list[tuple], compact: bool = False):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        col.markdown(kpi(*item, compact=compact), unsafe_allow_html=True)


def pill(text: str, kind: str | None = None) -> str:
    return f'<span class="pill pill-{kind or text}">{esc(text)}</span>'


def section(title: str, icon: str = ""):
    st.markdown(f'<div class="sec">{icon} {esc(title)}</div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "info"):
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)


def pct(p: float) -> str:
    return "<1%" if p < 0.01 else ">99%" if p > 0.99 else f"{p:.0%}"


def footer():
    st.markdown(f'<div class="foot">{APP_NAME} v{__version__} · Student Performance Prediction System · '
                'Built with Python, scikit-learn, FastAPI, Plotly & Streamlit</div>', unsafe_allow_html=True)


def score_gauge(score: float, reference: float, title: str = "Predicted final score", height: int = 280):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=score,
        delta={"reference": reference, "suffix": " vs class avg", "font": {"size": 14}},
        number={"suffix": "<span style='font-size:18px;color:#64748B'> / 100</span>", "font": {"size": 44}},
        title={"text": title, "font": {"size": 14, "color": SLATE}},
        gauge={"axis": {"range": [0, 100], "tickwidth": 0, "tickcolor": "#CBD5E1"},
               "bar": {"color": INDIGO, "thickness": 0.28}, "bgcolor": "white", "borderwidth": 0,
               "steps": [{"range": [0, 60], "color": "#FEE2E2"}, {"range": [60, 75], "color": "#FEF3C7"},
                         {"range": [75, 100], "color": "#D1FAE5"}],
               "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.8, "value": 60}}))
    fig.update_layout(height=height, margin=dict(l=25, r=25, t=50, b=0))
    return fig


# --------------------------------------------------------------------------- student input form
def student_inputs(prefix: str, values: dict | None = None, columns: int = 3) -> dict:
    """Render inputs for all features and return the chosen values."""
    values = {**DEFAULT_STUDENT, **(values or {})}
    out = {}
    cols = st.columns(columns)
    for i, f in enumerate(NUMERIC_FEATURES):
        key = f"{prefix}_{f.name}"
        cast = int if float(f.step).is_integer() and float(f.min).is_integer() else float
        current = st.session_state.get(key, values[f.name])
        st.session_state[key] = cast(min(max(float(current), f.min), f.max))  # normalise type & range
        with cols[i % columns]:
            unit = f" ({f.unit})" if f.unit and f.unit not in ("yrs",) else ""
            if f.name == "age":
                out[f.name] = st.number_input(f.label, int(f.min), int(f.max), key=key)
            else:
                out[f.name] = st.slider(f"{f.label}{unit}", cast(f.min), cast(f.max), step=cast(f.step),
                                        key=key, help=f.help or None)
    cols = st.columns(columns)
    for i, f in enumerate(CATEGORICAL_FEATURES):
        key = f"{prefix}_{f.name}"
        if st.session_state.get(key) not in f.options:
            st.session_state[key] = values[f.name] if values[f.name] in f.options else f.default
        with cols[i % columns]:
            if len(f.options) == 2:
                out[f.name] = st.segmented_control(f.label, list(f.options), key=key,
                                                   help=f.help or None) or f.default
            else:
                out[f.name] = st.selectbox(f.label, f.options, key=key, help=f.help or None)
    return out
```

### 3.12 `app.py`

```python
"""
EduPredict - Student Performance Prediction System
==================================================
Main entry point of the Streamlit web application.

Run:   python -m streamlit run app.py      (or double-click START_APP.bat)
"""
import streamlit as st

from core import APP_NAME, __version__
from core.ui import api_status, get_bundle, inject_css

st.set_page_config(page_title=f"{APP_NAME} · Student Performance Prediction", page_icon="🎓",
                   layout="wide", initial_sidebar_state="expanded")
inject_css()
bundle = get_bundle()
meta = bundle["meta"]

pages = [
    st.Page("views/dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True),
    st.Page("views/predict.py", title="Predict", icon=":material/psychology:"),
    st.Page("views/scenarios.py", title="Scenario Studio", icon=":material/tune:"),
    st.Page("views/students.py", title="Students", icon=":material/groups:"),
    st.Page("views/batch.py", title="Batch Upload", icon=":material/upload_file:"),
    st.Page("views/analytics.py", title="Analytics", icon=":material/insights:"),
    st.Page("views/model.py", title="Model", icon=":material/model_training:"),
    st.Page("views/api_docs.py", title="API", icon=":material/api:"),
    st.Page("views/about.py", title="About", icon=":material/info:"),
]
nav = st.navigation(pages, position="top")

with st.sidebar:
    st.markdown(f"### 🎓 {APP_NAME}")
    st.caption("Student Performance Prediction System")
    st.divider()
    st.markdown("**System status**")
    api = api_status()
    st.markdown(f'<div class="status"><span class="dot" style="background:#10B981"></span>'
                f'Model v{meta.get("version", 1)} · {meta["best_regressor"]}</div>'
                f'<div class="status"><span class="dot" style="background:#10B981"></span>'
                f'Accuracy {meta["accuracy"]:.1%} · R² {meta["r2"]:.2f}</div>'
                f'<div class="status"><span class="dot" style="background:{"#10B981" if api else "#CBD5E1"}"></span>'
                f'REST API {"online" if api else "offline"}</div>', unsafe_allow_html=True)
    st.caption(f"Trained {meta['trained_at'][:16].replace('T', ' ')} UTC")
    st.divider()
    st.page_link("views/predict.py", label="New prediction", icon=":material/add_circle:")
    st.page_link("views/batch.py", label="Upload a class", icon=":material/upload:")
    st.page_link("views/students.py", label="At-risk students", icon=":material/warning:")
    st.divider()
    st.caption(f"v{__version__} · for educational use")

nav.run()
```

### 3.13 `views/dashboard.py`

```python
"""Dashboard: overview of tracked students, risk and recent activity."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import APP_NAME
from core.db import history, list_students
from core.ui import (RISK_COLORS, api_status, chart, footer, get_bundle, kpi_row, pct, pill, section)

bundle = get_bundle()
meta = bundle["meta"]
students = list_students()
api = api_status()

st.markdown(f"""
<div class="hero">
  <h1>Welcome to {APP_NAME} 👋</h1>
  <p>Predict final exam scores, spot at-risk students early, understand <b>why</b>, and plan
     the actions that will make the biggest difference.</p>
  <div class="chips">
    <span class="chip">🤖 {meta['best_regressor']} · R² {meta['r2']:.2f}</span>
    <span class="chip">✅ {meta['best_classifier']} · {meta['accuracy']:.1%} accuracy</span>
    <span class="chip">📈 ROC AUC {meta['roc_auc']:.2f}</span>
    <span class="chip">🧪 Model v{meta.get('version', 1)}</span>
    <span class="chip">{'🟢 API online' if api else '⚪ API offline'}</span>
  </div>
</div>""", unsafe_allow_html=True)

if students.empty:
    st.info("No students yet. Add one on the **Predict** page or upload a class on **Batch Upload**.")
    st.page_link("views/predict.py", label="Make your first prediction", icon=":material/arrow_forward:")
    st.stop()

n = len(students)
high = int((students["risk_level"] == "High").sum())
medium = int((students["risk_level"] == "Medium").sum())
pass_rate = (students["predicted_result"] == "Pass").mean()
kpi_row([
    ("Students tracked", f"{n}", f"{students['class_group'].nunique()} class groups", "👥", "indigo"),
    ("High risk", f"{high}", f"{high / n:.0%} of students · {medium} medium", "🚨", "red"),
    ("Avg predicted score", f"{students['predicted_score'].mean():.1f}",
     f"class benchmark {bundle['class_average']:.1f}", "🎯", "indigo"),
    ("Predicted pass rate", f"{pass_rate:.0%}", f"{int((students['predicted_result'] == 'Fail').sum())} predicted to fail",
     "✅", "green"),
])
st.write("")

c1, c2, c3 = st.columns([1, 1.25, 1.25])
with c1:
    with st.container(border=True):
        counts = students["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.68, sort=False,
                               marker=dict(colors=[RISK_COLORS[k] for k in counts.index], line=dict(color="white", width=3)),
                               textinfo="none", hovertemplate="%{label}: %{value} students<extra></extra>"))
        fig.update_layout(title="Risk distribution", showlegend=True,
                          annotations=[dict(text=f"<b style='font-size:26px'>{n}</b><br><span style='color:#64748B'>students</span>",
                                            showarrow=False)])
        chart(fig, 300)
with c2:
    with st.container(border=True):
        fig = px.box(students, x="class_group", y="predicted_score", color="class_group", points="all",
                     labels={"class_group": "Class group", "predicted_score": "Predicted score"},
                     title="Predicted scores by class group")
        fig.add_hline(y=60, line_dash="dot", line_color="#EF4444", annotation_text="Pass mark")
        fig.update_layout(showlegend=False)
        chart(fig, 300)
with c3:
    with st.container(border=True):
        fig = px.scatter(students, x="study_hours_per_week", y="predicted_score", color="risk_level",
                         color_discrete_map=RISK_COLORS, hover_name="name",
                         labels={"study_hours_per_week": "Study hours / week", "predicted_score": "Predicted score",
                                 "risk_level": "Risk"}, title="Study effort vs predicted score")
        fig.update_traces(marker=dict(size=10, line=dict(color="white", width=1)))
        chart(fig, 300)

left, right = st.columns([1.5, 1])
with left:
    with st.container(border=True):
        section("Students needing attention", "🚨")
        watch = students.sort_values("pass_probability").head(8)
        st.dataframe(
            watch[["student_code", "name", "class_group", "predicted_score", "pass_probability", "risk_level"]],
            hide_index=True, width="stretch",
            column_config={
                "student_code": "ID", "name": "Student", "class_group": "Class",
                "predicted_score": st.column_config.NumberColumn("Score", format="%.1f"),
                "pass_probability": st.column_config.ProgressColumn("Pass chance", min_value=0, max_value=1, format="percent"),
                "risk_level": "Risk"})
        st.page_link("views/students.py", label="Open all student records", icon=":material/arrow_forward:")
with right:
    with st.container(border=True):
        section("Recent activity", "🕒")
        log = history(limit=7)
        names = dict(zip(students["student_code"], students["name"]))
        if log.empty:
            st.caption("No activity yet.")
        for _, r in log.iterrows():
            st.markdown(
                f'<div class="action"><div class="t">{names.get(r["student_code"], r["student_code"])}'
                f'<div class="muted">{r["created_at"].replace("T", " ")[:16]} · {r["source"]}</div></div>'
                f'<div class="p">{r["predicted_score"]:.1f} pts · {pct(r["pass_probability"])}</div>'
                f'{pill(r["risk_level"])}</div>', unsafe_allow_html=True)

st.write("")
q1, q2, q3, q4 = st.columns(4)
q1.page_link("views/predict.py", label="Predict a student", icon=":material/psychology:")
q2.page_link("views/scenarios.py", label="Plan improvements", icon=":material/tune:")
q3.page_link("views/batch.py", label="Upload a class CSV", icon=":material/upload_file:")
q4.page_link("views/model.py", label="Check model health", icon=":material/monitor_heart:")
footer()
```

### 3.14 `views/predict.py`

```python
"""Predict: single-student prediction with explanation, action plan and reports."""
import json

import plotly.graph_objects as go
import streamlit as st

from core.config import DEFAULT_STUDENT, FEATURES, LABELS, PASS_MARK
from core.db import get_student, next_code, upsert_student
from core.ml import action_plan, explain, predict_one, sensitivity
from core.report import student_report
from core.ui import (GREEN, INDIGO, RED, callout, chart, esc, footer, get_bundle, kpi_row, page_header, pct,
                     score_gauge, section, student_inputs)

bundle = get_bundle()
page_header("🔮", "Predict student performance",
            "Enter a student's details. Results, explanations and an action plan update instantly.")

PROFILES = {
    "Custom": None,
    "High achiever": dict(study_hours_per_week=25.0, attendance_percent=95.0, previous_exam_score=82,
                          assignments_completed=10, sleep_hours=7.5, tutoring="Yes"),
    "Average": dict(study_hours_per_week=15.0, attendance_percent=85.0, previous_exam_score=65,
                    assignments_completed=6, sleep_hours=7.0, tutoring="No"),
    "At risk": dict(study_hours_per_week=6.0, attendance_percent=70.0, previous_exam_score=50,
                    assignments_completed=3, sleep_hours=5.0, tutoring="No"),
}

# Load a student sent from the Students page
if code := st.session_state.pop("edit_student", None):
    rec = get_student(code)
    if rec:
        for f in FEATURES:
            st.session_state[f"p_{f}"] = rec[f]
        st.session_state["p_name"], st.session_state["p_code"] = rec["name"], rec["student_code"]
        st.session_state["p_group"] = rec["class_group"]
        st.session_state["p_profile"] = None


def apply_profile():
    prof = PROFILES.get(st.session_state.get("p_profile"))
    if prof:
        for k, v in {**DEFAULT_STUDENT, **prof}.items():
            st.session_state[f"p_{k}"] = v


st.session_state.setdefault("p_code", next_code())
st.session_state.setdefault("p_name", "")
st.session_state.setdefault("p_group", "CS-A")

left, right = st.columns([1, 1.35], gap="large")
with left:
    with st.container(border=True):
        section("Student", "🧑‍🎓")
        a, b, c = st.columns([1.4, 1, 1])
        a.text_input("Full name", key="p_name", placeholder="e.g. Riya Sharma")
        b.text_input("Student ID", key="p_code")
        c.text_input("Class / group", key="p_group")
        st.segmented_control("Quick profile", list(PROFILES), key="p_profile", on_change=apply_profile,
                             help="Load an example student, then fine-tune any value.")
    with st.container(border=True):
        section("Academic & lifestyle factors", "📚")
        student = student_inputs("p", columns=2)

result = predict_one(bundle, student)
contrib = explain(bundle, student)
plan, improved = action_plan(bundle, student)
score, prob, risk = result["predicted_score"], result["pass_probability"], result["risk_level"]
tone = {"Low": "green", "Medium": "amber", "High": "red"}[risk]

with right:
    kpi_row([
        ("Score", f"{score:.1f}", "out of 100", "🎯", "indigo"),
        ("Grade", result["predicted_grade"], f"pass mark {PASS_MARK}", "🏅", "indigo"),
        ("Pass chance", pct(prob), f"{result['predicted_result']} predicted", "📊", "green" if prob >= .5 else "red"),
        ("Risk", risk, "from pass chance", "🛡️", tone),
    ], compact=True)
    st.write("")
    with st.container(border=True):
        g, msg = st.columns([1.1, 1])
        with g:
            chart(score_gauge(score, bundle["class_average"]), 270)
        with msg:
            st.write("")
            if result["predicted_result"] == "Pass" and risk == "Low":
                callout("✅ <b>On track.</b> This student is very likely to pass. Keep the current habits.", "ok")
            elif result["predicted_result"] == "Pass":
                callout("⚠️ <b>Borderline.</b> Predicted to pass, but with little margin. Small improvements "
                        "will make the result much safer.", "info")
            else:
                callout("🚨 <b>At risk of failing.</b> Early support is recommended. See the action plan below.", "bad")
            st.write("")
            if not plan.empty:
                st.markdown(f'<div class="muted">Following the action plan could raise the score to '
                            f'<b style="color:#059669">{improved["predicted_score"]:.1f}</b> '
                            f'(grade {improved["predicted_grade"]}) with a pass chance of '
                            f'<b>{pct(improved["pass_probability"])}</b>.</div>', unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🧠 Why this prediction?", "🚀 Action plan", "🎚️ Sensitivity"])
    with t1:
        top = contrib.head(7)
        other = contrib.iloc[7:].sum()
        labels = [LABELS[i] for i in top.index] + (["Other factors"] if len(contrib) > 7 else [])
        vals = list(top.values) + ([other] if len(contrib) > 7 else [])
        fig = go.Figure(go.Waterfall(
            orientation="h", measure=["absolute"] + ["relative"] * len(vals) + ["total"],
            y=["Average student"] + labels + ["This student"],
            x=[bundle["baseline"]] + vals + [0],
            text=[f"{bundle['baseline']:.1f}"] + [f"{v:+.1f}" for v in vals] + [f"{bundle['baseline'] + sum(vals):.1f}"],
            textposition="outside", cliponaxis=False,
            increasing={"marker": {"color": GREEN}}, decreasing={"marker": {"color": RED}},
            totals={"marker": {"color": INDIGO}}, connector={"line": {"color": "#CBD5E1"}}))
        lo = min(bundle["baseline"], bundle["baseline"] + sum(vals)) - 12
        fig.update_layout(title="From the average student to this prediction (marks)",
                          xaxis_range=[max(0, lo), min(100, max(bundle["baseline"], score) + 14)],
                          yaxis_autorange="reversed", showlegend=False)
        chart(fig, 400)
        st.caption("Each bar shows how many marks a factor adds (green) or removes (red) compared with an "
                   "average student. Values come directly from the linear model, so they add up exactly.")
    with t2:
        if plan.empty:
            callout("🌟 No major changes needed. This student's habits are already strong.", "ok")
        else:
            for i, r in plan.iterrows():
                st.markdown(f'<div class="action"><div class="n">{i + 1}</div><div class="t">{esc(r["action"])}'
                            f'<div class="muted">{LABELS[r["feature"]]}: {r["from"]} → {r["to"]}</div></div>'
                            f'<div class="g">+{r["score_gain"]:.1f} marks</div>'
                            f'<div class="p">pass chance {r["probability_gain"]:+.0%}</div></div>',
                            unsafe_allow_html=True)
            st.caption("Gains are estimated by the model one action at a time; combined effect shown above.")
    with t3:
        sens = sensitivity(bundle, student)
        fig = go.Figure()
        fig.add_bar(y=sens["label"], x=sens["down"], orientation="h", name="Lower", marker_color=RED,
                    hovertemplate="%{y}: %{x:+.1f} marks<extra>lower</extra>")
        fig.add_bar(y=sens["label"], x=sens["up"], orientation="h", name="Higher", marker_color=GREEN,
                    hovertemplate="%{y}: %{x:+.1f} marks<extra>higher</extra>")
        fig.update_layout(barmode="overlay", title="Score change if each factor moves 15% of its range",
                          xaxis_title="Change in predicted score (marks)")
        chart(fig, 380)

st.write("")
with st.container(border=True):
    a, b, c, d = st.columns([1.3, 1, 1, 1])
    a.markdown('<div class="sec">💾 Save & share</div><div class="muted">Store this student in the records '
               'database or download a report.</div>', unsafe_allow_html=True)
    name = st.session_state["p_name"].strip() or "Unnamed student"
    code = st.session_state["p_code"].strip() or next_code()
    if b.button("Save to records", type="primary", icon=":material/save:", width="stretch"):
        upsert_student(code, name, student, result, class_group=st.session_state["p_group"].strip(),
                       source="predict", model_version=bundle["meta"].get("version"))
        st.toast(f"Saved {name} ({code})", icon="✅")
    pdf = student_report(name, code, student, result, contrib, plan, improved, bundle["meta"])
    c.download_button("PDF report", pdf, f"{code}_report.pdf", "application/pdf", icon=":material/picture_as_pdf:",
                      width="stretch")
    d.download_button("JSON", json.dumps({"student_code": code, "name": name, "features": student,
                                          "prediction": result}, indent=2, default=float),
                      f"{code}.json", "application/json", icon=":material/data_object:", width="stretch")
footer()
```

### 3.15 `views/scenarios.py`

```python
"""Scenario Studio: compare a student's current profile with an improvement scenario."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.config import DEFAULT_STUDENT, FEATURE_SPEC, FEATURES, LABELS, PASS_MARK
from core.db import list_students
from core.ml import predict_one, what_if
from core.ui import (GREEN, INDIGO, RED, SLATE, callout, chart, footer, get_bundle, kpi, page_header, pct, pill,
                     section)

bundle = get_bundle()
page_header("🎛️", "Scenario Studio",
            "Pick a student, change their habits, and see the predicted effect before it happens.")

students = list_students()
options = ["Example: at-risk student", "Example: average student"] + [
    f"{r.student_code} · {r.name}" for r in students.itertuples()]
EXAMPLES = {
    "Example: at-risk student": dict(DEFAULT_STUDENT, study_hours_per_week=6.0, attendance_percent=70.0,
                                     previous_exam_score=50, assignments_completed=3, sleep_hours=5.0),
    "Example: average student": dict(DEFAULT_STUDENT),
}

top = st.columns([2, 1])
choice = top[0].selectbox("Student", options, help="Students come from the records database.")
if choice in EXAMPLES:
    base = EXAMPLES[choice]
else:
    row = students[students["student_code"] == choice.split(" · ")[0]].iloc[0]
    base = {f: row[f] for f in FEATURES}

# reset scenario sliders when the student changes
if st.session_state.get("sc_student") != choice or "sc_study_hours_per_week" not in st.session_state:
    st.session_state["sc_student"] = choice
    for f in ["study_hours_per_week", "attendance_percent", "assignments_completed", "sleep_hours"]:
        spec = FEATURE_SPEC[f]
        st.session_state[f"sc_{f}"] = (int if float(spec.step).is_integer() else float)(base[f])
    st.session_state["sc_tutoring"] = base["tutoring"]

before = predict_one(bundle, base)

left, right = st.columns([1, 1.5], gap="large")
with left:
    with st.container(border=True):
        section("Change the plan", "🛠️")
        st.caption("Sliders start at the student's current values.")
        scenario = dict(base)
        for f in ["study_hours_per_week", "attendance_percent", "assignments_completed", "sleep_hours"]:
            spec = FEATURE_SPEC[f]
            cast = int if float(spec.step).is_integer() else float
            scenario[f] = st.slider(f"{spec.label}  ·  now {base[f]:g}", cast(spec.min), cast(spec.max),
                                    step=cast(spec.step), key=f"sc_{f}")
        scenario["tutoring"] = st.segmented_control("Private tutoring", ["Yes", "No"], key="sc_tutoring") or base["tutoring"]
        if st.button("Reset to current values", icon=":material/restart_alt:"):
            st.session_state.pop("sc_student", None)
            st.rerun()

after = predict_one(bundle, scenario)
d_score = after["predicted_score"] - before["predicted_score"]
d_prob = after["pass_probability"] - before["pass_probability"]

with right:
    a, b, c = st.columns(3)
    a.markdown(kpi("Current score", f"{before['predicted_score']:.1f}",
                   f"{pill(before['risk_level'])} &nbsp;pass {pct(before['pass_probability'])}", "📍", "indigo"),
               unsafe_allow_html=True)
    b.markdown(kpi("Scenario score", f"{after['predicted_score']:.1f}",
                   f"{pill(after['risk_level'])} &nbsp;pass {pct(after['pass_probability'])}", "🚀",
                   "green" if d_score >= 0 else "red"), unsafe_allow_html=True)
    c.markdown(kpi("Change", f"{d_score:+.1f}", f"pass chance {d_prob:+.0%} · grade "
                   f"{before['predicted_grade']} → {after['predicted_grade']}", "📈",
                   "green" if d_score > 0 else "red" if d_score < 0 else "indigo"), unsafe_allow_html=True)
    st.write("")
    if before["predicted_result"] == "Fail" and after["predicted_result"] == "Pass":
        callout("🎉 <b>This plan turns a predicted fail into a pass.</b>", "ok")
    elif after["predicted_result"] == "Fail":
        callout(f"🚨 Still predicted to fail. The score needs to reach {PASS_MARK}; try increasing study hours "
                "or completing more assignments.", "bad")
    elif d_score > 0:
        callout("✅ This plan improves the predicted outcome.", "ok")
    else:
        callout("ℹ️ Adjust the sliders on the left to build an improvement plan.", "info")

    with st.container(border=True):
        changed = [f for f in FEATURES if scenario[f] != base[f]]
        cats = ["Predicted score", "Pass chance (%)"]
        fig = go.Figure()
        fig.add_bar(x=cats, y=[before["predicted_score"], before["pass_probability"] * 100], name="Current",
                    marker_color="#CBD5E1", text=[f"{before['predicted_score']:.1f}", pct(before["pass_probability"])],
                    textposition="outside")
        fig.add_bar(x=cats, y=[after["predicted_score"], after["pass_probability"] * 100], name="Scenario",
                    marker_color=INDIGO, text=[f"{after['predicted_score']:.1f}", pct(after["pass_probability"])],
                    textposition="outside", cliponaxis=False)
        fig.add_hline(y=PASS_MARK, line_dash="dot", line_color=RED, annotation_text="Pass mark")
        fig.update_layout(barmode="group", yaxis_range=[0, 112], title="Current vs scenario" +
                          (f" · changed: {', '.join(LABELS[f] for f in changed)}" if changed else ""))
        chart(fig, 320)

st.write("")
with st.container(border=True):
    section("Explore one factor in detail", "🔬")
    f1, f2 = st.columns([1, 3])
    feat = f1.radio("Factor", ["study_hours_per_week", "attendance_percent", "assignments_completed",
                               "sleep_hours", "previous_exam_score"], format_func=lambda f: LABELS[f])
    spec = FEATURE_SPEC[feat]
    grid = np.linspace(spec.min, spec.max, 41)
    curve = what_if(bundle, scenario, feat, grid)
    fig = go.Figure()
    fig.add_scatter(x=curve[feat], y=curve["score"], name="Predicted score", line=dict(color=INDIGO, width=3))
    fig.add_scatter(x=curve[feat], y=curve["pass_probability"] * 100, name="Pass chance (%)", yaxis="y2",
                    line=dict(color=GREEN, width=3, dash="dash"))
    fig.add_hline(y=PASS_MARK, line_dash="dot", line_color=RED, annotation_text="Pass mark")
    fig.add_vline(x=scenario[feat], line_dash="dot", line_color=SLATE, annotation_text="Scenario")
    passing = curve[curve["pass_probability"] >= 0.5]
    fig.update_layout(title=f"Effect of {spec.label.lower()} (other factors from the scenario)",
                      xaxis_title=spec.label, yaxis=dict(title="Predicted score", range=[0, 100], dtick=20),
                      yaxis2=dict(title="Pass chance (%)", overlaying="y", side="right", range=[0, 100], dtick=20,
                                  showgrid=False))
    with f2:
        chart(fig, 380)
    if not passing.empty and after["predicted_result"] == "Fail" and feat != "sleep_hours":
        f1.markdown(f'<div class="callout info">Reaching about <b>{passing.iloc[0][feat]:.0f}</b> would make a '
                    'pass more likely than not.</div>', unsafe_allow_html=True)
footer()
```

### 3.16 `views/students.py`

```python
"""Students: records database with search, filters, details, history and reports."""
import plotly.graph_objects as go
import streamlit as st

from core.config import FEATURES, LABELS
from core.db import delete_student, history, list_students, upsert_student
from core.ml import action_plan, explain, predict_one
from core.report import student_report
from core.ui import (INDIGO, chart, footer, get_bundle, kpi_row, page_header, pct, pill, section)

bundle = get_bundle()
page_header("👥", "Student records", "Search, filter and follow up every student you have assessed.")

df = list_students()
if df.empty:
    st.info("No students saved yet.")
    st.page_link("views/predict.py", label="Add a student", icon=":material/add:")
    st.stop()

with st.container(border=True):
    a, b, c, d = st.columns([2, 1.2, 1.2, 1])
    q = a.text_input("Search", placeholder="Name or ID", label_visibility="collapsed", icon=":material/search:")
    groups = b.multiselect("Class", sorted(df["class_group"].unique()), placeholder="All classes",
                           label_visibility="collapsed")
    risks = c.multiselect("Risk", ["High", "Medium", "Low"], placeholder="All risk levels",
                          label_visibility="collapsed")
    if d.button("New student", icon=":material/person_add:", width="stretch", type="primary"):
        for k in [k for k in st.session_state if k.startswith("p_")]:
            del st.session_state[k]
        st.switch_page("views/predict.py")

view = df.copy()
if q:
    view = view[view["name"].str.contains(q, case=False) | view["student_code"].str.contains(q, case=False)]
if groups:
    view = view[view["class_group"].isin(groups)]
if risks:
    view = view[view["risk_level"].isin(risks)]

kpi_row([
    ("Showing", f"{len(view)}", f"of {len(df)} students", "👥", "indigo"),
    ("High risk", f"{int((view['risk_level'] == 'High').sum())}", "need support now", "🚨", "red"),
    ("Medium risk", f"{int((view['risk_level'] == 'Medium').sum())}", "monitor closely", "⚠️", "amber"),
    ("Avg score", f"{view['predicted_score'].mean():.1f}" if len(view) else "-", "predicted", "🎯", "indigo"),
])
st.write("")

table_col, detail_col = st.columns([1.55, 1], gap="large")
with table_col:
    with st.container(border=True):
        section("Records", "📋")
        st.caption("Click a row to open the student's profile.")
        sel = st.dataframe(
            view[["student_code", "name", "class_group", "predicted_score", "predicted_grade", "pass_probability",
                  "risk_level"]],
            hide_index=True, width="stretch", height=470, on_select="rerun", selection_mode="single-row",
            key="students_table",
            column_config={
                "student_code": "ID", "name": "Student", "class_group": "Class",
                "predicted_score": st.column_config.NumberColumn("Score", format="%.1f"),
                "predicted_grade": st.column_config.TextColumn("Grade", width=50),
                "pass_probability": st.column_config.ProgressColumn("Pass chance", min_value=0, max_value=1,
                                                                    format="percent", width=130),
                "risk_level": st.column_config.TextColumn("Risk", width=70)})
        st.download_button("Export to CSV", view.to_csv(index=False).encode(), "students.csv", "text/csv",
                           icon=":material/download:")

rows = sel.selection.rows if sel and sel.selection else []
code = view.iloc[rows[0]]["student_code"] if rows else (view.iloc[0]["student_code"] if len(view) else None)

with detail_col:
    if code is None:
        st.info("No students match the filters.")
    else:
        rec = df[df["student_code"] == code].iloc[0]
        student = {f: rec[f] for f in FEATURES}
        current = predict_one(bundle, student)
        with st.container(border=True):
            st.markdown(f'<div class="sec">🧑‍🎓 {rec["name"]}</div><div class="muted">{code} · class '
                        f'{rec["class_group"] or "-"} · updated {str(rec["updated_at"])[:16].replace("T", " ")}</div>',
                        unsafe_allow_html=True)
            st.write("")
            m1, m2, m3 = st.columns(3)
            m1.metric("Score", f"{current['predicted_score']:.1f}",
                      f"{current['predicted_score'] - rec['predicted_score']:+.1f} vs saved"
                      if abs(current['predicted_score'] - rec['predicted_score']) >= 0.05 else None)
            m2.metric("Pass chance", pct(current["pass_probability"]))
            m3.metric("Grade", current["predicted_grade"])
            st.markdown(f'Risk: {pill(current["risk_level"])} &nbsp; Result: {pill(current["predicted_result"])}',
                        unsafe_allow_html=True)

            with st.expander("Profile", expanded=False):
                st.dataframe({"Factor": [LABELS[f] for f in FEATURES], "Value": [str(student[f]) for f in FEATURES]},
                             hide_index=True, width="stretch")
            hist = history(code)
            if len(hist) > 1:
                h = hist.iloc[::-1]
                fig = go.Figure(go.Scatter(x=h["created_at"], y=h["predicted_score"], mode="lines+markers",
                                           line=dict(color=INDIGO, width=3)))
                fig.add_hline(y=60, line_dash="dot", line_color="#EF4444")
                fig.update_layout(title="Score history", yaxis_range=[0, 100])
                chart(fig, 220)
            else:
                st.caption(f"Prediction history: {len(hist)} record(s). Re-assess the student to track progress.")

            plan, improved = action_plan(bundle, student)
            pdf = student_report(rec["name"], code, student, current, explain(bundle, student), plan, improved,
                                 bundle["meta"])
            b1, b2 = st.columns(2)
            b1.download_button("PDF report", pdf, f"{code}_report.pdf", "application/pdf",
                               icon=":material/picture_as_pdf:", width="stretch")
            if b2.button("Edit / re-assess", icon=":material/edit:", width="stretch"):
                for k in [k for k in st.session_state if k.startswith("p_")]:
                    del st.session_state[k]
                st.session_state["edit_student"] = code
                st.switch_page("views/predict.py")
            b3, b4 = st.columns(2)
            if b3.button("Re-score", icon=":material/refresh:", width="stretch"):
                upsert_student(code, rec["name"], student, current, class_group=rec["class_group"], notes=rec["notes"],
                               source="rescore", model_version=bundle["meta"].get("version"))
                st.toast("Prediction refreshed", icon="🔄")
                st.rerun()
            with b4.popover("Delete", icon=":material/delete:", width="stretch"):
                st.write(f"Delete **{rec['name']}** ({code})? This cannot be undone.")
                if st.button("Yes, delete", type="primary", key="confirm_delete"):
                    delete_student(code)
                    st.toast(f"Deleted {code}", icon="🗑️")
                    st.rerun()
footer()
```

### 3.17 `views/batch.py`

```python
"""Batch Upload: validate a class CSV, predict every student and save the results."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import FEATURES
from core.data import validate_students
from core.db import next_code, upsert_student
from core.ml import predict
from core.ui import (RISK_COLORS, callout, chart, footer, get_bundle, get_data, kpi_row, page_header, section)

bundle = get_bundle()
page_header("📂", "Batch upload", "Upload a whole class as a CSV file and assess every student in seconds.")

template = get_data()[FEATURES].sample(20, random_state=3).reset_index(drop=True)
template.insert(0, "name", [f"Sample Student {i + 1}" for i in range(len(template))])

with st.container(border=True):
    a, b = st.columns([2, 1], gap="large")
    with a:
        upload = st.file_uploader("Class CSV", type=["csv"], help="One row per student. Required columns: "
                                  + ", ".join(FEATURES) + ". Optional: name, student_code.")
    with b:
        section("Need a file?", "📄")
        st.caption("Download the template, fill it in (Excel works), and upload it.")
        st.download_button("Download template CSV", template.to_csv(index=False).encode(), "class_template.csv",
                           "text/csv", icon=":material/download:", width="stretch")
        use_demo = st.toggle("Use the 20-student sample instead", value=upload is None)

raw = None
if upload is not None:
    try:
        raw = pd.read_csv(upload)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")
elif use_demo:
    raw = template

if raw is None:
    st.info("Upload a CSV or switch on the sample to see results.")
    st.stop()

clean, problems = validate_students(raw)
if problems:
    with st.expander(f"⚠️ {len(problems)} data issue(s) found", expanded=clean.empty):
        for p in problems:
            st.markdown(f"- {p}")
if clean.empty:
    st.error("No valid rows to predict.")
    st.stop()

preds = predict(bundle, clean)
out = pd.concat([clean, preds], axis=1)
if "name" not in out.columns:
    out.insert(0, "name", [f"Student {i + 1}" for i in range(len(out))])

n = len(out)
kpi_row([
    ("Students", f"{n}", f"{len(raw) - n} skipped" if len(raw) > n else "all rows valid", "👥", "indigo"),
    ("Avg predicted score", f"{out['predicted_score'].mean():.1f}", f"median {out['predicted_score'].median():.1f}",
     "🎯", "indigo"),
    ("Predicted pass rate", f"{(out['predicted_result'] == 'Pass').mean():.0%}",
     f"{int((out['predicted_result'] == 'Fail').sum())} predicted to fail", "✅", "green"),
    ("High risk", f"{int((out['risk_level'] == 'High').sum())}", "need support now", "🚨", "red"),
])
st.write("")

c1, c2 = st.columns([1, 1.6])
with c1:
    with st.container(border=True):
        counts = out["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.65, sort=False, textinfo="percent",
                               marker=dict(colors=[RISK_COLORS[k] for k in counts.index], line=dict(color="white", width=3))))
        fig.update_layout(title="Risk levels")
        chart(fig, 320)
with c2:
    with st.container(border=True):
        fig = px.histogram(out, x="predicted_score", color="risk_level", nbins=20, color_discrete_map=RISK_COLORS,
                           category_orders={"risk_level": ["Low", "Medium", "High"]},
                           labels={"predicted_score": "Predicted score", "risk_level": "Risk"},
                           title="Predicted score distribution")
        fig.add_vline(x=60, line_dash="dot", line_color="#0F172A", annotation_text="Pass mark")
        fig.update_layout(bargap=.08)
        chart(fig, 320)

with st.container(border=True):
    section("Results", "📋")
    show = out.sort_values("pass_probability")
    lead = [c for c in ("name", "predicted_score", "predicted_grade", "predicted_result", "pass_probability",
                        "risk_level") if c in show.columns]
    show = show[lead + [c for c in show.columns if c not in lead]]
    st.dataframe(show, hide_index=True, width="stretch", height=380, column_config={
        "pass_probability": st.column_config.ProgressColumn("Pass chance", min_value=0, max_value=1, format="percent"),
        "predicted_score": st.column_config.NumberColumn("Score", format="%.1f"),
        "name": "Student", "predicted_grade": "Grade", "predicted_result": "Result", "risk_level": "Risk"})
    s1, s2, s3 = st.columns([1, 1, 1.2])
    s1.download_button("Download results CSV", out.to_csv(index=False).encode(), "class_predictions.csv", "text/csv",
                       icon=":material/download:", type="primary", width="stretch")
    group = s2.text_input("Class / group for saving", value="Batch", label_visibility="collapsed",
                          placeholder="Class / group")
    if s3.button(f"Save all {n} students to records", icon=":material/save:", width="stretch"):
        start = int(next_code().split("-")[1])
        for i, r in out.reset_index(drop=True).iterrows():
            code = str(r["student_code"]) if "student_code" in out.columns and pd.notna(r.get("student_code")) else f"STU-{start + i}"
            upsert_student(code, str(r["name"]), r[FEATURES].to_dict(), r[preds.columns].to_dict(), class_group=group,
                           source="batch", model_version=bundle["meta"].get("version"))
        st.toast(f"Saved {n} students", icon="✅")
        callout(f"✅ Saved {n} students to the records database.", "ok")
        st.page_link("views/students.py", label="Open student records", icon=":material/arrow_forward:")
footer()
```

### 3.18 `views/analytics.py`

```python
"""Analytics: interactive exploration of the training dataset."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import CATEGORICAL, LABELS, NUMERIC, PASS_MARK
from core.ui import (RESULT_COLORS, chart, footer, get_data, kpi_row, page_header, section)

df = get_data()
page_header("📊", "Analytics", f"Explore the {len(df):,}-student training dataset. Filters apply to every chart.")

with st.container(border=True):
    section("Filters", "🔎")
    a, b, c, d = st.columns(4)
    gender = a.multiselect("Gender", sorted(df["gender"].unique()), placeholder="All")
    parent = b.multiselect("Parent education", ["High School", "Bachelor", "Master"], placeholder="All")
    tutoring = c.multiselect("Tutoring", ["Yes", "No"], placeholder="All")
    hours = d.slider("Study hours / week", 0.0, 40.0, (0.0, 40.0), 1.0)

view = df[df["study_hours_per_week"].between(*hours)]
for col, sel in [("gender", gender), ("parent_education", parent), ("tutoring", tutoring)]:
    if sel:
        view = view[view[col].isin(sel)]
if view.empty:
    st.warning("No students match these filters.")
    st.stop()

kpi_row([
    ("Students", f"{len(view):,}", f"{len(view) / len(df):.0%} of dataset", "👥", "indigo"),
    ("Average score", f"{view['final_score'].mean():.1f}", f"std {view['final_score'].std():.1f}", "🎯", "indigo"),
    ("Pass rate", f"{(view['result'] == 'Pass').mean():.0%}", f"pass mark {PASS_MARK}", "✅", "green"),
    ("Avg study hours", f"{view['study_hours_per_week'].mean():.1f}", "per week", "📚", "indigo"),
])
st.write("")

r1, r2 = st.columns(2)
with r1:
    with st.container(border=True):
        fig = px.histogram(view, x="final_score", color="result", nbins=40, color_discrete_map=RESULT_COLORS,
                           labels={"final_score": "Final score", "result": ""}, title="Final score distribution")
        fig.add_vline(x=PASS_MARK, line_dash="dot", line_color="#0F172A", annotation_text="Pass mark")
        fig.update_layout(bargap=.05)
        chart(fig, 360)
with r2:
    with st.container(border=True):
        x = st.selectbox("Compare final score with", [c for c in NUMERIC], index=0, format_func=lambda c: LABELS[c])
        fig = px.scatter(view, x=x, y="final_score", color="result", opacity=.55, color_discrete_map=RESULT_COLORS,
                         labels={x: LABELS[x], "final_score": "Final score", "result": ""},
                         title=f"{LABELS[x]} vs final score")
        m, b0 = np.polyfit(view[x], view["final_score"], 1)
        xs = np.linspace(view[x].min(), view[x].max(), 50)
        fig.add_scatter(x=xs, y=m * xs + b0, mode="lines", name=f"Trend ({m:+.2f} per unit)",
                        line=dict(color="#0F172A", width=2, dash="dash"))
        chart(fig, 300)

r3, r4 = st.columns(2)
with r3:
    with st.container(border=True):
        bands = pd.cut(view["study_hours_per_week"], [-0.1, 5, 10, 15, 20, 25, 40],
                       labels=["0-5", "5-10", "10-15", "15-20", "20-25", "25+"])
        rate = view.groupby(bands, observed=False)["result"].apply(lambda s: (s == "Pass").mean() * 100).reset_index()
        fig = px.bar(rate, x="study_hours_per_week", y="result", text_auto=".0f",
                     labels={"study_hours_per_week": "Study hours / week", "result": "Pass rate (%)"},
                     title="Pass rate by weekly study hours")
        fig.update_traces(marker_color="#4F46E5", textposition="outside", cliponaxis=False)
        fig.update_layout(yaxis_range=[0, 110])
        chart(fig, 360)
with r4:
    with st.container(border=True):
        cat = st.selectbox("Group by", CATEGORICAL, index=CATEGORICAL.index("parent_education"),
                           format_func=lambda c: LABELS[c])
        fig = px.box(view, x=cat, y="final_score", color=cat, labels={cat: LABELS[cat], "final_score": "Final score"},
                     title=f"Final score by {LABELS[cat].lower()}")
        fig.update_layout(showlegend=False)
        chart(fig, 300)

with st.container(border=True):
    corr = view[NUMERIC + ["final_score"]].corr().round(2)
    names = [LABELS.get(c, "Final score") for c in corr.columns]
    fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
                               text=corr.values, texttemplate="%{text:.2f}", showscale=False))
    fig.update_layout(title="Correlation matrix (numeric features)", yaxis_autorange="reversed")
    chart(fig, 430)

with st.expander(f"🔎 Browse filtered data ({len(view):,} rows)"):
    st.dataframe(view, width="stretch", height=360, hide_index=True)
    st.download_button("Download filtered data", view.to_csv(index=False).encode(), "filtered_students.csv",
                       icon=":material/download:")
footer()
```

### 3.19 `views/model.py`

```python
"""Model: model card, evaluation metrics, diagnostics and retraining."""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.config import LABELS
from core.ml import save_bundle, train
from core.ui import (GREEN, INDIGO, RED, chart, footer, get_bundle, kpi_row, page_header, reload_bundle, section)

bundle = get_bundle()
meta = bundle["meta"]
page_header("🧠", "Model performance & monitoring",
            "How the models were trained, how well they perform on unseen students, and how to retrain them.")

reg_best, cls_best = bundle["reg_table"].iloc[0], bundle["cls_table"].iloc[0]
kpi_row([
    ("Score model", meta["best_regressor"], f"version {meta.get('version', 1)}", "🤖", "indigo"),
    ("R² (test)", f"{reg_best['R²']:.3f}", f"5-fold CV {reg_best['CV R²']:.3f} ± {reg_best['CV R² std']:.3f}", "📐", "indigo"),
    ("Avg error", f"±{reg_best['MAE']:.2f}", f"marks (MAE) · RMSE {reg_best['RMSE']:.2f}", "🎯", "indigo"),
    ("Pass/Fail accuracy", f"{cls_best['Accuracy']:.1%}", f"{meta['best_classifier']} · AUC {cls_best['ROC AUC']:.3f}",
     "✅", "green"),
], compact=True)
st.write("")

tab_cmp, tab_diag, tab_card = st.tabs(["📊 Model comparison", "🩺 Diagnostics", "🪪 Model card & retraining"])

with tab_cmp:
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            section("Regression: predict final score", "📈")
            st.dataframe(bundle["reg_table"].style.format(
                {"R²": "{:.3f}", "MAE": "{:.2f}", "RMSE": "{:.2f}", "CV R²": "{:.3f}", "CV R² std": "{:.3f}"})
                .highlight_max(subset=["R²", "CV R²"], color="#D1FAE5")
                .highlight_min(subset=["MAE", "RMSE"], color="#D1FAE5"), hide_index=True, width="stretch")
            rt = bundle["reg_table"]
            fig = go.Figure(go.Bar(x=rt["Model"], y=rt["CV R²"], error_y=dict(type="data", array=rt["CV R² std"]),
                                   marker_color=[INDIGO if m == meta["best_regressor"] else "#C7D2FE" for m in rt["Model"]],
                                   text=[f"{v:.3f}" for v in rt["CV R²"]], textposition="outside", cliponaxis=False))
            fig.update_layout(title="5-fold cross-validated R²", yaxis_range=[0, 1])
            chart(fig, 300)
    with b:
        with st.container(border=True):
            section("Classification: predict Pass / Fail", "✅")
            st.dataframe(bundle["cls_table"].style.format(
                {c: "{:.1%}" if c in ("Accuracy", "CV accuracy") else "{:.3f}" for c in bundle["cls_table"].columns[1:]})
                .highlight_max(subset=["Accuracy", "ROC AUC", "F1 (Fail)"], color="#D1FAE5"),
                hide_index=True, width="stretch")
            ct = bundle["cls_table"]
            fig = go.Figure()
            for col, color in [("Accuracy", INDIGO), ("F1 (Fail)", "#A5B4FC"), ("ROC AUC", GREEN)]:
                fig.add_bar(x=ct["Model"], y=ct[col], name=col, marker_color=color)
            fig.update_layout(barmode="group", title="Classifier metrics (test set)", yaxis_range=[0, 1])
            chart(fig, 300)
    st.caption(f"Trained on {bundle['n_train']} students and tested on {bundle['n_test']} unseen students "
               "(stratified 80/20 split). The best model of each type is selected automatically. "
               "Linear models win because the habit–score relationship in this data is mostly linear.")

with tab_diag:
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            imp = bundle["importance"][::-1]
            fig = go.Figure(go.Bar(x=imp.values, y=[LABELS[i] for i in imp.index], orientation="h",
                                   marker=dict(color=imp.values, colorscale=[[0, "#C7D2FE"], [1, INDIGO]]),
                                   text=[f"{v:.0%}" for v in imp.values], textposition="outside", cliponaxis=False))
            fig.update_layout(title="Feature importance (Random Forest)", xaxis_tickformat=".0%",
                              xaxis_range=[0, float(imp.max()) * 1.18])
            chart(fig, 380)
    with b:
        with st.container(border=True):
            fpr, tpr = bundle["roc"]
            fig = go.Figure()
            fig.add_scatter(x=fpr, y=tpr, fill="tozeroy", fillcolor="rgba(79,70,229,.12)",
                            line=dict(color=INDIGO, width=3), name=f"{meta['best_classifier']} (AUC {cls_best['ROC AUC']:.3f})")
            fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(color="#94A3B8", dash="dash"), name="Random guess")
            fig.update_layout(title="ROC curve (predicting Pass)", xaxis_title="False positive rate",
                              yaxis_title="True positive rate")
            chart(fig, 380)
    c, d, e = st.columns(3)
    with c:
        with st.container(border=True):
            ap = pd.DataFrame({"Actual": bundle["test_actual"], "Predicted": bundle["test_pred"],
                               "Result": bundle["test_result"]})
            fig = px.scatter(ap, x="Actual", y="Predicted", color="Result", opacity=.7,
                             color_discrete_map={"Pass": GREEN, "Fail": RED}, title="Actual vs predicted score")
            fig.add_scatter(x=[30, 100], y=[30, 100], mode="lines", line=dict(color="#0F172A", dash="dash"),
                            name="Perfect")
            chart(fig, 330)
    with d:
        with st.container(border=True):
            resid = bundle["test_pred"] - bundle["test_actual"]
            fig = px.histogram(x=resid, nbins=30, labels={"x": "Prediction error (marks)"},
                               title=f"Error distribution · mean {np.mean(resid):+.2f}")
            fig.update_traces(marker_color=INDIGO)
            fig.add_vline(x=0, line_dash="dot", line_color="#0F172A")
            fig.update_layout(yaxis_title="Students", bargap=.05)
            chart(fig, 330)
    with e:
        with st.container(border=True):
            cm = bundle["confusion"]
            fig = go.Figure(go.Heatmap(z=cm, x=["Pass", "Fail"], y=["Pass", "Fail"], colorscale="Blues",
                                       text=cm, texttemplate="<b>%{text}</b>", textfont=dict(size=20), showscale=False))
            fig.update_layout(title="Confusion matrix", xaxis_title="Predicted", yaxis_title="Actual",
                              yaxis_autorange="reversed")
            chart(fig, 330)
            st.caption(f"{cm[1][1]} of {cm[1].sum()} failing students correctly flagged; "
                       f"{cm[0][1]} passing students flagged for extra support.")

with tab_card:
    a, b = st.columns([1.3, 1], gap="large")
    with a:
        with st.container(border=True):
            section("Model card", "🪪")
            card = {
                "Version": meta.get("version", 1), "Trained at (UTC)": meta["trained_at"].replace("T", " "),
                "Training time": f"{meta['training_seconds']} s", "Rows": meta["rows"],
                "Data fingerprint": meta["data_sha256"], "scikit-learn": meta["sklearn_version"],
                "Score model": meta["best_regressor"], "Pass/Fail model": meta["best_classifier"],
                "Preprocessing": "StandardScaler + OneHotEncoder (Pipeline)",
                "Validation": "Stratified 80/20 split + 5-fold CV",
                "Intended use": "Early identification of students needing support",
                "Limitations": "Synthetic training data; not for high-stakes decisions",
            }
            st.dataframe(pd.DataFrame({"Property": card.keys(), "Value": [str(v) for v in card.values()]}),
                         hide_index=True, width="stretch")
            st.download_button("Download metadata (JSON)", json.dumps(meta, indent=2), "model_metadata.json",
                               "application/json", icon=":material/download:")
    with b:
        with st.container(border=True):
            section("Retrain models", "🔁")
            st.caption("Retrains all candidate models on the current dataset, re-runs cross-validation, selects the "
                       "best models and saves them as a new version. Takes about 10 seconds.")
            if st.button("Retrain now", type="primary", icon=":material/model_training:", width="stretch"):
                with st.status("Retraining models...", expanded=True) as status:
                    st.write("Training 4 regressors and 3 classifiers with 5-fold cross-validation...")
                    new = train()
                    st.write(f"Best: {new['meta']['best_regressor']} (R² {new['meta']['r2']:.3f}), "
                             f"{new['meta']['best_classifier']} (accuracy {new['meta']['accuracy']:.1%})")
                    m = save_bundle(new)
                    reload_bundle()
                    status.update(label=f"Saved model version {m['version']}", state="complete")
                st.toast(f"Model v{m['version']} is live", icon="🚀")
footer()
```

### 3.20 `views/api_docs.py`

```python
"""API: REST API status, documentation and a live tester."""
import json

import pandas as pd
import requests
import streamlit as st

from core.config import API_HOST, API_PORT, DEFAULT_STUDENT
from core.ui import api_status, callout, footer, page_header, section

BASE = f"http://{API_HOST}:{API_PORT}"
page_header("🔌", "REST API", "Integrate predictions into other systems (LMS, ERP, mobile apps) over HTTP.")

status = api_status()
if status:
    callout(f"🟢 <b>API online</b> at <code>{BASE}</code> · model v{status.get('model_version')} · "
            f"interactive docs at <a href='{BASE}/docs' target='_blank'>{BASE}/docs</a>", "ok")
else:
    callout("⚪ <b>API offline.</b> START_APP.bat starts it automatically. To start it manually run "
            "<code>python -m uvicorn api:app --port 8000</code> in the project folder.", "info")
st.write("")

left, right = st.columns([1.1, 1], gap="large")
with left:
    with st.container(border=True):
        section("Endpoints", "📚")
        st.dataframe(pd.DataFrame([
            ("GET", "/health", "Service and model status"),
            ("GET", "/model", "Model card: version, metrics, features"),
            ("GET", "/schema", "Input fields with allowed ranges and options"),
            ("POST", "/predict", "Predict one student"),
            ("POST", "/predict/batch", "Predict up to 1,000 students"),
            ("POST", "/explain", "Prediction + per-feature explanation + action plan"),
        ], columns=["Method", "Path", "Description"]), hide_index=True, width="stretch")
    with st.container(border=True):
        section("Example request", "🧾")
        body = json.dumps(DEFAULT_STUDENT, indent=2)
        t1, t2 = st.tabs(["Python", "PowerShell"])
        t1.code(f'import requests\n\nstudent = {body}\n\nr = requests.post("{BASE}/predict", json=student)\nprint(r.json())',
                language="python")
        t2.code(f"$body = '{json.dumps(DEFAULT_STUDENT)}'\n"
                f"Invoke RestMethod -Uri {BASE}/predict -Method Post -ContentType 'application/json' -Body $body"
                .replace("Invoke RestMethod", "Invoke-RestMethod"), language="powershell")
with right:
    with st.container(border=True):
        section("Try it live", "⚡")
        payload = st.text_area("Request body (JSON)", json.dumps(DEFAULT_STUDENT, indent=2), height=300)
        endpoint = st.segmented_control("Endpoint", ["/predict", "/explain"], default="/predict")
        if st.button("Send request", type="primary", icon=":material/send:", disabled=not status):
            try:
                r = requests.post(BASE + (endpoint or "/predict"), json=json.loads(payload), timeout=5)
                st.caption(f"HTTP {r.status_code} · {r.elapsed.total_seconds() * 1000:.0f} ms")
                st.json(r.json())
            except json.JSONDecodeError:
                st.error("The request body is not valid JSON.")
            except Exception as exc:
                st.error(f"Request failed: {exc}")
        if not status:
            st.caption("Start the API to enable live requests.")
footer()
```

### 3.21 `views/about.py`

```python
"""About: project overview, architecture and technology stack."""
import streamlit as st

from core import APP_NAME, __version__
from core.ui import footer, get_bundle, get_data, page_header, section

bundle, df = get_bundle(), get_data()
meta = bundle["meta"]
page_header("ℹ️", f"About {APP_NAME}", "Student Performance Prediction System · AI / Machine Learning project")

a, b = st.columns([1.2, 1], gap="large")
with a:
    with st.container(border=True):
        section("The problem", "🎯")
        st.markdown("""
Teachers often find out a student is struggling only after the final exam, when it is too late to help.
**EduPredict** predicts each student's final exam score and pass/fail outcome *early*, from study habits,
attendance, previous results and background, so support can be given in time.

**What it does**
- Predicts the **final score (0–100)**, **grade**, **pass probability** and **risk level**
- Explains **why**, showing the marks each factor adds or removes
- Builds an **action plan** ranked by the improvement the model expects
- Lets teachers test **what-if scenarios** before recommending changes
- Manages **student records** with history and downloadable **PDF reports**
- Scores **whole classes** from a CSV file
- Exposes everything through a documented **REST API**
""")
    with st.container(border=True):
        section("Machine-learning approach", "🧠")
        st.markdown(f"""
1. **Data:** {len(df):,} students × 11 features (synthetic, reproducible, generated with a fixed seed).
2. **Preprocessing:** `StandardScaler` for numeric and `OneHotEncoder` for categorical features inside a
   scikit-learn `Pipeline`, so training and prediction always use identical transformations.
3. **Models compared:** Linear, Ridge, Random Forest and Gradient Boosting regressors; Logistic Regression,
   Random Forest and Gradient Boosting classifiers.
4. **Validation:** stratified 80/20 hold-out split plus 5-fold cross-validation.
5. **Selected:** {meta['best_regressor']} (R² {meta['r2']:.3f}, CV R² {meta['cv_r2']:.3f}) and
   {meta['best_classifier']} (accuracy {meta['accuracy']:.1%}, ROC AUC {meta['roc_auc']:.3f}).
6. **Explainability:** exact additive contributions from the linear model; risk bands from the classifier's
   probability (Low ≥ 75%, Medium 40–75%, High < 40%).
""")
with b:
    with st.container(border=True):
        section("Architecture", "🏗️")
        st.graphviz_chart("""
digraph G {
  rankdir=TB; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#C7D2FE", fillcolor="#EEF2FF"];
  edge [color="#94A3B8"];
  data [label="student_performance.csv\\n(dataset)", fillcolor="#F1F5F9", color="#CBD5E1"];
  ml [label="core/ml.py\\ntraining · selection · explainability"];
  reg [label="models/\\nversioned model registry", fillcolor="#F1F5F9", color="#CBD5E1"];
  db [label="data/edupredict.db\\nSQLite student records", fillcolor="#F1F5F9", color="#CBD5E1"];
  ui [label="Streamlit web app\\n(app.py + views/)", fillcolor="#E0E7FF"];
  api [label="FastAPI REST API\\n(api.py)", fillcolor="#E0E7FF"];
  pdf [label="core/report.py\\nPDF reports"];
  user [label="Teachers", shape=ellipse, fillcolor="#ECFDF5", color="#A7F3D0"];
  ext [label="Other systems", shape=ellipse, fillcolor="#ECFDF5", color="#A7F3D0"];
  data -> ml -> reg; reg -> ui; reg -> api; ui -> db; ui -> pdf; user -> ui; ext -> api;
}""", width="stretch")
    with st.container(border=True):
        section("Technology stack", "🧰")
        st.markdown("""
| Layer | Technology |
|---|---|
| Language | Python 3 |
| Data | Pandas, NumPy |
| Machine learning | scikit-learn |
| Web app | Streamlit (multi-page) |
| Charts | Plotly |
| REST API | FastAPI + Uvicorn + Pydantic |
| Storage | SQLite |
| Reports | ReportLab (PDF) |
| Testing | pytest |
""")
    st.caption(f"Version {__version__} · model v{meta.get('version', 1)}. Predictions support, and do not "
               "replace, a teacher's professional judgement.")
footer()
```

### 3.22 `api.py`

```python
"""
EduPredict REST API (FastAPI)
=============================
Run:   python -m uvicorn api:app --port 8000
Docs:  http://127.0.0.1:8000/docs   (interactive Swagger UI)
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from core import APP_NAME, __version__
from core.config import CATEGORICAL_FEATURES, LABELS, NUMERIC_FEATURES, get_logger
from core.ml import action_plan, explain, load_bundle, model_summary, predict

log = get_logger("api")
STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE["bundle"] = load_bundle()
    log.info("API started with model v%s", STATE["bundle"]["meta"].get("version"))
    yield


app = FastAPI(
    title=f"{APP_NAME} API",
    version=__version__,
    description="Predict student exam performance, explain predictions and get improvement plans.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Student(BaseModel):
    """One student's features. Ranges match the training data."""
    model_config = ConfigDict(json_schema_extra={"example": {
        "study_hours_per_week": 15, "attendance_percent": 85, "previous_exam_score": 65,
        "assignments_completed": 6, "sleep_hours": 7, "age": 19, "gender": "Male",
        "parent_education": "High School", "tutoring": "No", "internet_access": "Yes", "extracurricular": "No"}})

    study_hours_per_week: float = Field(ge=0, le=40, description="Self-study hours per week")
    attendance_percent: float = Field(ge=40, le=100, description="Class attendance (%)")
    previous_exam_score: float = Field(ge=30, le=100, description="Previous exam score")
    assignments_completed: int = Field(ge=0, le=10, description="Assignments completed out of 10")
    sleep_hours: float = Field(ge=4, le=10, description="Average sleep per night (hours)")
    age: int = Field(ge=17, le=22)
    gender: Literal["Male", "Female"]
    parent_education: Literal["High School", "Bachelor", "Master"]
    tutoring: Literal["Yes", "No"]
    internet_access: Literal["Yes", "No"]
    extracurricular: Literal["Yes", "No"]


class Prediction(BaseModel):
    predicted_score: float
    predicted_grade: str
    predicted_result: Literal["Pass", "Fail"]
    pass_probability: float
    risk_level: Literal["Low", "Medium", "High"]


class BatchRequest(BaseModel):
    students: list[Student] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    count: int
    predictions: list[Prediction]


class Contribution(BaseModel):
    feature: str
    label: str
    marks: float


class Action(BaseModel):
    action: str
    feature: str
    score_gain: float
    probability_gain: float


class Explanation(BaseModel):
    prediction: Prediction
    baseline_score: float
    contributions: list[Contribution]
    action_plan: list[Action]
    projected_if_followed: Prediction


def _bundle() -> dict:
    if "bundle" not in STATE:
        STATE["bundle"] = load_bundle()
    return STATE["bundle"]


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in df.to_dict("records")]


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", tags=["system"])
def health():
    meta = _bundle()["meta"]
    return {"status": "ok", "app": APP_NAME, "version": __version__, "model_version": meta.get("version"),
            "trained_at": meta.get("trained_at")}


@app.get("/model", tags=["system"])
def model_info():
    return model_summary(_bundle())


@app.get("/schema", tags=["system"])
def schema():
    return {
        "numeric": [{"name": f.name, "label": f.label, "min": f.min, "max": f.max, "unit": f.unit}
                    for f in NUMERIC_FEATURES],
        "categorical": [{"name": f.name, "label": f.label, "options": list(f.options)} for f in CATEGORICAL_FEATURES],
    }


@app.post("/predict", response_model=Prediction, tags=["predictions"])
def predict_one(student: Student):
    res = _records(predict(_bundle(), student.model_dump()))[0]
    log.info("API /predict -> %.1f (%s)", res["predicted_score"], res["risk_level"])
    return res


@app.post("/predict/batch", response_model=BatchResponse, tags=["predictions"])
def predict_batch(req: BatchRequest):
    df = pd.DataFrame([s.model_dump() for s in req.students])
    preds = _records(predict(_bundle(), df))
    log.info("API /predict/batch -> %s students", len(preds))
    return {"count": len(preds), "predictions": preds}


@app.post("/explain", response_model=Explanation, tags=["predictions"])
def explain_one(student: Student):
    b = _bundle()
    s = student.model_dump()
    try:
        pred = _records(predict(b, s))[0]
        contrib = explain(b, s)
        plan, improved = action_plan(b, s)
    except Exception as exc:  # pragma: no cover - defensive
        log.exception("explain failed")
        raise HTTPException(500, f"Explanation failed: {exc}") from exc
    return {
        "prediction": pred,
        "baseline_score": round(b["baseline"], 2),
        "contributions": [{"feature": k, "label": LABELS[k], "marks": round(float(v), 2)} for k, v in contrib.items()],
        "action_plan": [{"action": r["action"], "feature": r["feature"], "score_gain": float(r["score_gain"]),
                         "probability_gain": float(r["probability_gain"])} for _, r in plan.iterrows()],
        "projected_if_followed": {k: (v.item() if hasattr(v, "item") else v) for k, v in improved.items()},
    }
```

### 3.23 `train.py`

```python
"""
Train, evaluate and save the models from the command line.

Run:  python train.py
Prints the full model comparison and saves a new version to models/.
"""
import pandas as pd

from core.data import load_dataset
from core.ml import save_bundle, train


def main() -> None:
    df = load_dataset()
    bundle = train(df)
    meta = save_bundle(bundle)
    pd.set_option("display.width", 160)
    print(f"Dataset: {len(df)} students | train {bundle['n_train']} | test {bundle['n_test']}\n")
    print("Regression models (predict final score):")
    print(bundle["reg_table"].round(3).to_string(index=False))
    print(f"-> selected: {bundle['best_reg']}\n")
    print("Classification models (predict Pass/Fail):")
    print(bundle["cls_table"].round(3).to_string(index=False))
    print(f"-> selected: {bundle['best_cls']}\n")
    print("Confusion matrix [Pass, Fail]:\n", bundle["confusion"])
    print("\nFeature importance (Random Forest):")
    print(bundle["importance"].round(3).to_string())
    print(f"\nSaved model version {meta['version']} to models/")


if __name__ == "__main__":
    main()
```

### 3.24 `generate_dataset.py`

```python
"""
Generate the project dataset (student_performance.csv).

Run:  python generate_dataset.py
The data is synthetic and reproducible (fixed random seed); see core/data.py for the formula.
"""
from core.config import DATA_FILE
from core.data import generate_dataset

if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv(DATA_FILE, index=False)
    print(f"Saved {DATA_FILE.name} with {len(df)} rows")
    print(df["result"].value_counts().to_string())
```

### 3.25 `tests/conftest.py`

```python
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def bundle():
    from core.ml import load_bundle
    return load_bundle()


@pytest.fixture
def student():
    from core.config import DEFAULT_STUDENT
    return dict(DEFAULT_STUDENT)


@pytest.fixture
def at_risk(student):
    return dict(student, study_hours_per_week=6.0, attendance_percent=70.0, previous_exam_score=50,
                assignments_completed=3, sleep_hours=5.0)


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    import core.db as db
    monkeypatch.setattr(db, "DB_FILE", tmp_path / "test.db")
    db.init_db()
    return db
```

### 3.26 `tests/test_data.py`

```python
import pandas as pd

from core.config import FEATURES, PASS_MARK
from core.data import generate_dataset, validate_students


def test_dataset_is_reproducible():
    assert generate_dataset().equals(generate_dataset())


def test_dataset_shape_and_targets():
    df = generate_dataset()
    assert len(df) == 1000
    assert set(FEATURES) <= set(df.columns)
    assert df["final_score"].between(0, 100).all()
    assert ((df["final_score"] >= PASS_MARK) == (df["result"] == "Pass")).all()
    assert (df["result"] == "Pass").sum() == 639


def test_validation_accepts_clean_rows():
    df = generate_dataset(20)
    clean, problems = validate_students(df)
    assert len(clean) == 20 and problems == []


def test_validation_reports_missing_columns():
    clean, problems = validate_students(pd.DataFrame({"age": [19]}))
    assert clean.empty and "Missing required columns" in problems[0]


def test_validation_clips_and_skips_bad_rows():
    df = generate_dataset(5)
    df.loc[0, "study_hours_per_week"] = 99       # out of range -> clipped
    df.loc[1, "tutoring"] = "maybe"              # invalid category -> skipped
    df.loc[2, "gender"] = "female"               # wrong case -> fixed
    clean, problems = validate_students(df)
    assert len(clean) == 4
    assert clean["study_hours_per_week"].max() == 40
    assert "Female" in set(clean["gender"])
    assert any("skipped" in p for p in problems)
```

### 3.27 `tests/test_ml.py`

```python
import pytest

from core.ml import action_plan, explain, grade_for, predict, predict_one, risk_for, sensitivity, what_if


def test_model_quality(bundle):
    meta = bundle["meta"]
    assert meta["r2"] > 0.75
    assert meta["cv_r2"] > 0.75
    assert meta["accuracy"] > 0.80
    assert meta["roc_auc"] > 0.85


def test_predict_one_fields(bundle, student):
    r = predict_one(bundle, student)
    assert set(r) == {"predicted_score", "predicted_grade", "predicted_result", "pass_probability", "risk_level"}
    assert 0 <= r["predicted_score"] <= 100 and 0 <= r["pass_probability"] <= 1


def test_known_predictions(bundle, student, at_risk):
    avg = predict_one(bundle, student)
    assert avg["predicted_score"] == pytest.approx(61.1, abs=0.2)
    assert avg["predicted_result"] == "Pass"
    risky = predict_one(bundle, at_risk)
    assert risky["predicted_result"] == "Fail" and risky["risk_level"] == "High"


def test_more_study_never_hurts(bundle, student):
    curve = what_if(bundle, student, "study_hours_per_week", [0, 10, 20, 30, 40])
    assert curve["score"].is_monotonic_increasing


def test_explanation_adds_up(bundle, student):
    contrib = explain(bundle, student)
    total = bundle["baseline"] + contrib.sum()
    assert total == pytest.approx(predict_one(bundle, student)["predicted_score"], abs=0.1)


def test_action_plan_improves(bundle, at_risk):
    plan, improved = action_plan(bundle, at_risk)
    assert not plan.empty and (plan["score_gain"] > 0).all()
    assert improved["predicted_score"] > predict_one(bundle, at_risk)["predicted_score"]


def test_batch_and_sensitivity(bundle, student):
    import pandas as pd
    df = pd.DataFrame([student] * 5)
    assert len(predict(bundle, df)) == 5
    sens = sensitivity(bundle, student)
    assert sens.iloc[-1]["feature"] == "study_hours_per_week"  # strongest driver


@pytest.mark.parametrize("score,grade", [(90, "A"), (80, "B"), (70, "C"), (61, "D"), (40, "F")])
def test_grades(score, grade):
    assert grade_for(score) == grade


@pytest.mark.parametrize("p,risk", [(0.9, "Low"), (0.5, "Medium"), (0.1, "High")])
def test_risk(p, risk):
    assert risk_for(p) == risk
```

### 3.28 `tests/test_db_report.py`

```python
from core.ml import action_plan, explain, predict_one
from core.report import student_report


def test_student_crud(temp_db, bundle, student):
    db = temp_db
    res = predict_one(bundle, student)
    code = db.next_code()
    db.upsert_student(code, "Test Student", student, res, class_group="T1")
    assert db.count_students() == 1
    assert db.get_student(code)["name"] == "Test Student"
    db.upsert_student(code, "Renamed", student, res, class_group="T1")  # update, not duplicate
    assert db.count_students() == 1 and db.get_student(code)["name"] == "Renamed"
    assert len(db.history(code)) == 2
    db.delete_student(code)
    assert db.count_students() == 0


def test_seed_demo(temp_db, bundle):
    from core.data import generate_dataset
    assert temp_db.seed_demo(bundle, generate_dataset(), n=10) == 10
    assert temp_db.seed_demo(bundle, generate_dataset(), n=10) == 0  # only seeds an empty database


def test_pdf_report(bundle, at_risk):
    res = predict_one(bundle, at_risk)
    plan, improved = action_plan(bundle, at_risk)
    pdf = student_report("Test", "STU-1", at_risk, res, explain(bundle, at_risk), plan, improved, bundle["meta"])
    assert pdf[:4] == b"%PDF" and len(pdf) > 2000
```

### 3.29 `tests/test_api.py`

```python
import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_model_and_schema(client):
    assert client.get("/model").json()["best_classifier"]
    assert len(client.get("/schema").json()["numeric"]) == 6


def test_predict(client, student):
    r = client.post("/predict", json=student)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_result"] == "Pass" and body["risk_level"] in {"Low", "Medium", "High"}


def test_predict_rejects_invalid_input(client, student):
    assert client.post("/predict", json=dict(student, attendance_percent=150)).status_code == 422
    assert client.post("/predict", json=dict(student, gender="Other")).status_code == 422
    bad = dict(student)
    bad.pop("age")
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client, student, at_risk):
    r = client.post("/predict/batch", json={"students": [student, at_risk]})
    assert r.status_code == 200 and r.json()["count"] == 2
    assert r.json()["predictions"][1]["predicted_result"] == "Fail"


def test_explain(client, at_risk):
    body = client.post("/explain", json=at_risk).json()
    assert body["contributions"] and body["action_plan"]
    assert body["projected_if_followed"]["predicted_score"] > body["prediction"]["predicted_score"]
```

### 3.30 `tests/test_app.py`

```python
"""Smoke tests: every page of the Streamlit app renders without exceptions."""
from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")

PAGES = ["dashboard", "predict", "scenarios", "students", "batch", "analytics", "model", "api_docs", "about"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, temp_db, bundle):
    from core.data import generate_dataset
    temp_db.seed_demo(bundle, generate_dataset(), n=15)
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    at.switch_page(f"views/{page}.py").run()
    assert not at.exception, [e.value for e in at.exception]


def test_predict_profile_switch(temp_db):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page("views/predict.py").run()
    seg = next(s for s in at.get("segmented_control") if s.label == "Quick profile")
    seg.set_value("At risk").run()
    assert not at.exception
    assert any("At risk of failing" in m.value for m in at.markdown)
```

### 3.31 `tests/test_flows.py`

```python
"""End-to-end UI flows driven through Streamlit's AppTest."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app(page: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.switch_page(f"views/{page}.py").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_save_prediction_creates_record(temp_db):
    at = _app("predict")
    at.text_input(key="p_name").set_value("Flow Test").run()
    at.text_input(key="p_code").set_value("STU-7777").run()
    _button(at, "Save to records").click().run()
    assert not at.exception
    rec = temp_db.get_student("STU-7777")
    assert rec and rec["name"] == "Flow Test"


def test_edit_loads_student_into_predict(temp_db, bundle, at_risk):
    from core.ml import predict_one
    temp_db.upsert_student("STU-5555", "Edit Me", at_risk, predict_one(bundle, at_risk), class_group="X")
    at = _app("students")
    _button(at, "Edit / re-assess").click().run()
    assert not at.exception
    assert at.session_state["p_name"] == "Edit Me"
    assert at.session_state["p_study_hours_per_week"] == 6.0


def test_delete_student(temp_db, bundle, student):
    from core.ml import predict_one
    temp_db.upsert_student("STU-4444", "Delete Me", student, predict_one(bundle, student))
    at = _app("students")
    _button(at, "Yes, delete").click().run()
    assert not at.exception
    assert temp_db.get_student("STU-4444") is None


def test_batch_save(temp_db):
    at = _app("batch")
    _button(at, "Save all 20 students to records").click().run()
    assert not at.exception
    assert temp_db.count_students() == 20


def test_retrain(temp_db, monkeypatch, tmp_path):
    import core.ml as ml
    monkeypatch.setattr(ml, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(ml, "MODEL_FILE", tmp_path / "model.joblib")
    monkeypatch.setattr(ml, "MODEL_META", tmp_path / "metadata.json")
    at = _app("model")
    _button(at, "Retrain now").click().run()
    assert not at.exception
    assert (tmp_path / "model.joblib").exists()
```

### 3.32 `START_APP.bat`

```bat
@echo off
title EduPredict - Student Performance Prediction System
cd /d "%~dp0"
echo ==============================================================
echo    EduPredict - Student Performance Prediction System
echo ==============================================================
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10+ from python.org and tick
  echo "Add python.exe to PATH", then run this file again.
  pause
  exit /b 1
)
echo [1/3] Checking libraries (first run can take a few minutes)...
python -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo Library installation failed. Check your internet connection and try again.
  pause
  exit /b 1
)
echo [2/3] Starting the REST API on http://127.0.0.1:8000  (docs: /docs)
start "EduPredict API" /min python -m uvicorn api:app --host 127.0.0.1 --port 8000
echo [3/3] Starting the web app on http://localhost:8501
echo.
echo The app opens in your browser. Keep this window open while you use it.
echo Close this window (and the minimised "EduPredict API" window) to stop.
echo.
python -m streamlit run app.py --server.port 8501 --server.headless false
pause
```

### 3.33 `tools/take_screenshots.py`

```python
"""Capture full-resolution screenshots of every page of the running app (headless Edge/Chrome).

Usage (app must be running at http://localhost:8501, API optional at :8000):
    python tools/take_screenshots.py screenshots
Requires:  python -m pip install playwright   (uses the installed Edge/Chrome; no browser download)
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "screenshots")
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://localhost:8501"


def settle(page, extra=1200):
    page.wait_for_timeout(500)
    page.wait_for_function(
        "() => { const w = document.querySelector('[data-testid=\"stStatusWidget\"]');"
        " return !w || !w.innerText.includes('Running'); }", timeout=120000)
    page.wait_for_function(  # plotly charts drawn
        "() => [...document.querySelectorAll('.js-plotly-plot')].every(p => p.querySelector('.main-svg'))",
        timeout=60000)
    page.wait_for_function(  # data grids drawn
        "() => [...document.querySelectorAll('[data-testid=\"stDataFrame\"]')].filter(d => d.offsetParent !== null && !d.closest('details:not([open])')).every(d => d.querySelector('canvas'))",
        timeout=60000)
    page.wait_for_timeout(extra + 1500)


def open_page(page, path, height):
    page.set_viewport_size({"width": 1500, "height": height})
    page.goto(f"{URL}/{path}")
    page.locator('[data-testid="stMainBlockContainer"], .block-container').first.wait_for(timeout=120000)
    page.wait_for_timeout(1500)
    settle(page, 2000)


def shot(page, name):
    page.screenshot(path=OUT / name)
    print("saved", name)


with sync_playwright() as p:
    try:
        browser = p.chromium.launch(channel="msedge", headless=True)
    except Exception:
        browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1500, "height": 1000}, color_scheme="light", device_scale_factor=1.25)

    open_page(page, "", 1320)
    shot(page, "01_dashboard.png")

    open_page(page, "predict", 1250)
    shot(page, "02_predict_average.png")

    page.get_by_text("At risk", exact=True).first.click()
    settle(page)
    page.get_by_role("tab", name="Action plan").click()
    settle(page)
    shot(page, "03_predict_at_risk_action_plan.png")

    open_page(page, "scenarios", 1250)
    slider = page.locator('[data-testid="stSlider"]').first.locator('[role="slider"], input[type="range"]').first
    slider.focus()
    for _ in range(20):
        slider.press("ArrowRight")
    settle(page)
    shot(page, "04_scenario_studio.png")

    open_page(page, "students", 1050)
    shot(page, "05_student_records.png")

    open_page(page, "batch", 1300)
    shot(page, "06_batch_upload.png")

    open_page(page, "analytics", 1500)
    shot(page, "07_analytics.png")

    open_page(page, "model", 1050)
    shot(page, "08_model_comparison.png")
    page.get_by_role("tab", name="Diagnostics").click()
    settle(page)
    page.set_viewport_size({"width": 1500, "height": 1200})
    settle(page)
    shot(page, "09_model_diagnostics.png")

    open_page(page, "api_docs", 1000)
    shot(page, "10_rest_api.png")

    open_page(page, "about", 1150)
    shot(page, "11_about.png")

    browser.close()
print("done")
```

### 3.34 `tools/make_report.py`

```python
"""Build Project_Report.pdf for EduPredict - Student Performance Prediction System.

Usage (after `python train.py` and `python tools/take_screenshots.py screenshots`):
    python tools/make_report.py .
"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

from core import __version__  # noqa: E402
from core.config import LABELS  # noqa: E402
from core.ml import load_bundle  # noqa: E402

SHOTS = ROOT / "screenshots"
OUT = ROOT / "Project_Report.pdf"

bundle = load_bundle()
meta = bundle["meta"]
df = pd.read_csv(ROOT / "student_performance.csv")
rt, ct = bundle["reg_table"], bundle["cls_table"]
best_r, best_c = rt.iloc[0], ct.iloc[0]
cm_ = bundle["confusion"]
imp = bundle["importance"]

ss = getSampleStyleSheet()
INDIGO = colors.HexColor("#4338CA")
INK = colors.HexColor("#0F172A")
title = ParagraphStyle("t", parent=ss["Title"], textColor=INDIGO, fontSize=26, leading=32)
sub = ParagraphStyle("s", parent=ss["Normal"], alignment=TA_CENTER, fontSize=12.5, textColor=colors.HexColor("#475569"),
                     leading=17)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], textColor=INDIGO, fontSize=16, spaceBefore=10, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=INK, fontSize=12.5, spaceBefore=8)
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10.5, leading=15, textColor=INK)
bullet = ParagraphStyle("bl", parent=body, leftIndent=14, bulletIndent=4)
cap = ParagraphStyle("c", parent=ss["Italic"], alignment=TA_CENTER, fontSize=9, textColor=colors.grey, leading=12)
code = ParagraphStyle("code", parent=ss["Code"], fontSize=8.8, leading=12, backColor=colors.HexColor("#F1F5F9"),
                      borderPadding=6, leftIndent=6, rightIndent=6)
cell = ParagraphStyle("cell", parent=body, fontSize=9.3, leading=12)

W = A4[0] - 4 * cm


def bullets(items):
    return [Paragraph(i, bullet, bulletText="•") for i in items]


def table(rows, widths=None, wrap=False):
    if wrap:
        rows = [rows[0]] + [[Paragraph(str(c), cell) for c in r] for r in rows[1:]]
    t = Table(rows, colWidths=widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INDIGO),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.3),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2FF")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def shot(name, caption, max_h=21 * cm):
    p = SHOTS / name
    w, h = PILImage.open(p).size
    dw, dh = W, W * h / w
    if dh > max_h:
        dh, dw = max_h, max_h * w / h
    img = Image(str(p), width=dw, height=dh)
    img.hAlign = "CENTER"
    return [KeepTogether([img, Spacer(1, 4), Paragraph(caption, cap)]), Spacer(1, 12)]


story = []
# ---------------------------------------------------------------- cover
story += [Spacer(1, 2.6 * cm),
          Paragraph("EduPredict", title),
          Paragraph("Student Performance Prediction System", ParagraphStyle("t2", parent=title, fontSize=17,
                                                                           textColor=INK, leading=22)),
          Spacer(1, 8),
          Paragraph("AI / Machine Learning Project Report<br/>Predict · Explain · Act", sub),
          Spacer(1, 1.4 * cm)]
story.append(table([
    ["Item", "Details"],
    ["Project category", "Machine Learning (Suggested topic 2: Student Performance Prediction)"],
    ["Student name", "______________________________"],
    ["Enrollment / Roll no.", "______________________________"],
    ["College", "______________________________"],
    ["GitHub repository", "______________________________"],
    ["Version", f"{__version__} (model v{meta['version']})"],
    ["Technologies", "Python, Pandas, NumPy, scikit-learn, Streamlit, Plotly, FastAPI, SQLite, ReportLab, pytest"],
], widths=[4.6 * cm, W - 4.6 * cm], wrap=True))
story.append(PageBreak())

# ---------------------------------------------------------------- 1 overview
story.append(Paragraph("1. Project Overview", h1))
story.append(Paragraph(
    "Teachers usually find out a student is struggling only after the final exam, when it is too late to help. "
    "<b>EduPredict</b> is a complete machine-learning application that predicts each student's <b>final exam "
    "score (0-100)</b>, <b>grade</b>, <b>Pass/Fail outcome</b> and <b>risk level</b> early, from study habits, "
    "attendance, previous results and background. It explains <b>why</b> each prediction was made, recommends "
    "the actions that would help most, and lets teachers test <b>what-if</b> scenarios before giving advice. "
    "It is built like a real product: a multi-page web app, a REST API for other systems, a student-records "
    "database, PDF reports, a versioned model registry and an automated test suite.", body))
story.append(Paragraph("Key features", h2))
story += bullets([
    "<b>Dashboard</b> - class overview: students tracked, high-risk count, predicted pass rate, risk "
    "distribution, scores by class group and a list of students needing attention.",
    "<b>Predict</b> - live prediction with score gauge, grade, pass chance and risk; quick profiles for demos.",
    "<b>Explainable AI</b> - a waterfall chart showing exactly how many marks each factor adds or removes "
    "compared with an average student (contributions add up to the prediction).",
    "<b>Personal action plan</b> - improvements ranked by expected marks gained, plus a sensitivity chart.",
    "<b>Scenario Studio</b> - change a student's habits with sliders and compare current vs scenario; "
    "explore one factor across its full range and see the level needed to pass.",
    "<b>Student records</b> - save assessments to a SQLite database, search, filter, view history, "
    "re-assess, re-score, delete, export CSV and download a one-page <b>PDF report</b> per student.",
    "<b>Batch upload</b> - score a whole class from a CSV (with validation and a template), download the "
    "results or save them all to records.",
    "<b>Analytics</b> - interactive filters and charts over the 1,000-student dataset.",
    "<b>Model monitoring</b> - model comparison, diagnostics (ROC, residuals, confusion matrix), model card "
    "and one-click retraining with versioning.",
    "<b>REST API</b> (FastAPI) - /predict, /predict/batch, /explain, /model, /schema, /health with "
    "automatic OpenAPI documentation and input validation.",
])
story.append(Paragraph("Objectives", h2))
story += bullets([
    "Identify students at risk of failing early, so support can be given in time.",
    "Find which factors (study hours, attendance, assignments, etc.) affect performance most.",
    "Compare several machine-learning algorithms and automatically use the most accurate ones.",
    "Turn predictions into clear, explainable, actionable advice through an easy web interface.",
    "Make the model usable by other software through a documented REST API.",
])

# ---------------------------------------------------------------- 2 architecture
story.append(PageBreak())
story.append(Paragraph("2. System Architecture", h1))
story.append(Paragraph(
    "The code is organised in layers. All machine-learning logic lives in the <b>core</b> package and is "
    "shared by the web app, the REST API, the command-line trainer and the tests, so every channel gives "
    "identical predictions.", body))
story.append(Spacer(1, 6))
story.append(table([
    ["Layer", "Components", "Flow"],
    ["1. Data", "student_performance.csv, core/data.py", "load, validate and clean data"],
    ["2. Machine learning", "core/ml.py, models/ registry", "train, compare, select, explain, plan"],
    ["3. Interfaces", "Streamlit web app (app.py + views/), FastAPI REST API (api.py), train.py CLI",
     "all call the same core functions"],
    ["4. Storage & output", "core/db.py (SQLite), core/report.py (PDF)", "records, history, reports"],
], widths=[3.4 * cm, 7.6 * cm, W - 11 * cm], wrap=True))
story.append(Spacer(1, 8))
story.append(table([
    ["File / folder", "Purpose"],
    ["app.py", "Streamlit entry point: page config, theme, top navigation, sidebar system status"],
    ["views/", "One file per page: dashboard, predict, scenarios, students, batch, analytics, model, api_docs, about"],
    ["core/config.py", "Paths, constants, feature definitions (ranges, defaults, help text), risk and grade bands, logging"],
    ["core/data.py", "Dataset generation (fixed seed), loading and validation/cleaning of uploaded CSVs"],
    ["core/ml.py", "Pipelines, model comparison, cross-validation, model registry, prediction, explanation, "
                   "what-if, sensitivity and action plan"],
    ["core/db.py", "SQLite student records and prediction history"],
    ["core/report.py", "One-page PDF report per student (ReportLab)"],
    ["core/ui.py", "Design system: CSS, Plotly theme, KPI cards, gauge, shared input form"],
    ["api.py", "FastAPI REST API with Pydantic validation and OpenAPI docs"],
    ["train.py", "Command-line training: prints metrics and saves a new model version"],
    ["tests/", "pytest suite: data, ML, database, PDF, API and full UI tests"],
    ["START_APP.bat", "One-click launcher: installs libraries, starts the API and the web app"],
    ["student_performance.csv", "Dataset (1,000 students)"],
], widths=[4.2 * cm, W - 4.2 * cm], wrap=True))

# ---------------------------------------------------------------- 3 dataset
story.append(Paragraph("3. Dataset", h1))
pass_rate = (df["result"] == "Pass").mean()
story.append(Paragraph(
    f"File <b>student_performance.csv</b> contains {len(df):,} student records with 11 input features and "
    f"2 targets (final_score and result). The average final score is {df['final_score'].mean():.1f} and the "
    f"pass rate is {pass_rate:.0%} (pass mark 60). The data is synthetic: it is generated by "
    "<i>core/data.py</i> with a fixed random seed using realistic relationships between habits and scores plus "
    "random noise, so results can be reproduced exactly.", body))
story.append(Spacer(1, 6))
story.append(table([
    ["Column", "Type", "Description"],
    ["study_hours_per_week", "Numeric", "Self-study hours per week (0 - 40)"],
    ["attendance_percent", "Numeric", "Class attendance (40 - 100 %)"],
    ["previous_exam_score", "Numeric", "Score in the previous exam (30 - 100)"],
    ["assignments_completed", "Numeric", "Assignments completed out of 10"],
    ["sleep_hours", "Numeric", "Average sleep per night (4 - 10 h)"],
    ["age", "Numeric", "17 - 22 years"],
    ["gender", "Categorical", "Male / Female"],
    ["parent_education", "Categorical", "High School / Bachelor / Master"],
    ["tutoring", "Categorical", "Takes private tutoring (Yes / No)"],
    ["internet_access", "Categorical", "Internet at home (Yes / No)"],
    ["extracurricular", "Categorical", "Takes part in activities (Yes / No)"],
    ["final_score", "Target", "Final exam score - regression target"],
    ["result", "Target", "Pass if final_score >= 60, else Fail - classification target"],
], widths=[4.6 * cm, 2.6 * cm, W - 7.2 * cm]))

# ---------------------------------------------------------------- 4 methodology
story.append(PageBreak())
story.append(Paragraph("4. Methodology", h1))
story += bullets([
    "<b>Preprocessing:</b> numeric features are standardised with StandardScaler and categorical features are "
    "one-hot encoded, inside a scikit-learn ColumnTransformer + Pipeline, so identical processing is applied in "
    "training, in the web app and in the API.",
    "<b>Validation:</b> stratified 80/20 split (800 training, 200 unseen test students) plus 5-fold "
    "cross-validation on the training set.",
    "<b>Regression models</b> (final score): Linear Regression, Ridge Regression, Random Forest and Gradient "
    "Boosting, compared with R², MAE, RMSE and cross-validated R².",
    "<b>Classification models</b> (Pass/Fail): Logistic Regression, Random Forest and Gradient Boosting, "
    "compared with accuracy, precision/recall/F1 for the Fail class, ROC AUC and cross-validated accuracy.",
    "<b>Automatic model selection</b> picks the best model of each type; the chosen models are saved to a "
    "<b>versioned model registry</b> (models/model.joblib + metadata.json with metrics, data hash and library "
    "versions).",
    "<b>Explainability:</b> each factor's contribution is computed exactly from the linear model as "
    "(student value - average value) x coefficient. The contributions plus the average-student baseline add up "
    "to the prediction, so explanations are faithful, not approximate.",
    "<b>Risk level:</b> Low (pass probability 75% or more), Medium (40-75%), High (below 40%). "
    "<b>Grades:</b> A >= 85, B >= 75, C >= 65, D >= 60, F below 60.",
    "<b>Action plan:</b> for each changeable habit (study hours, attendance, assignments, sleep, tutoring) the "
    "model predicts the gain from reaching a realistic target; actions are ranked by expected marks gained.",
    "<b>Quality:</b> input validation (Pydantic in the API, cleaning of uploaded CSVs), logging, and an automated "
    "pytest suite covering data, models, database, PDF reports, API and every UI page.",
])

# ---------------------------------------------------------------- 5 results
story.append(Paragraph("5. Results", h1))
story.append(Paragraph(f"Regression - predicting the final score (test set, {bundle['n_test']} students)", h2))
story.append(table([["Model", "R²", "MAE", "RMSE", "CV R² (5-fold)"]] +
                   [[r["Model"], f"{r['R²']:.3f}", f"{r['MAE']:.2f}", f"{r['RMSE']:.2f}",
                     f"{r['CV R²']:.3f} ± {r['CV R² std']:.3f}"] for _, r in rt.iterrows()],
                   widths=[4.6 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 3.6 * cm]))
story.append(Spacer(1, 8))
story.append(Paragraph("Classification - predicting Pass / Fail (test set)", h2))
story.append(table([["Model", "Accuracy", "Precision (Fail)", "Recall (Fail)", "F1 (Fail)", "ROC AUC", "CV acc."]] +
                   [[r["Model"], f"{r['Accuracy']:.1%}", f"{r['Precision (Fail)']:.3f}", f"{r['Recall (Fail)']:.3f}",
                     f"{r['F1 (Fail)']:.3f}", f"{r['ROC AUC']:.3f}", f"{r['CV accuracy']:.1%}"]
                    for _, r in ct.iterrows()],
                   widths=[3.9 * cm, 1.9 * cm, 2.6 * cm, 2.3 * cm, 1.8 * cm, 1.8 * cm, 1.7 * cm]))
story.append(Spacer(1, 8))
fails, caught = int(cm_[1].sum()), int(cm_[1][1])
top = [f"{LABELS.get(k, k).lower()} ({v:.0%})" for k, v in imp.head(4).items()]
story.append(Paragraph("Key findings", h2))
story += bullets([
    f"<b>{bundle['best_reg']}</b> gave the best score predictions: R² = {best_r['R²']:.3f}, i.e. it explains "
    f"about {best_r['R²']:.0%} of the variation in final scores; predictions are on average within "
    f"{best_r['MAE']:.1f} marks of the real score.",
    f"<b>{bundle['best_cls']}</b> predicted Pass/Fail with {best_c['Accuracy']:.1%} accuracy and ROC AUC "
    f"{best_c['ROC AUC']:.2f}. Of {fails} test students who actually failed, {caught} were correctly flagged.",
    f"Cross-validation (R² {best_r['CV R²']:.2f} ± {best_r['CV R² std']:.2f}) confirms the results are stable "
    "and not due to one lucky split.",
    "Linear models beat tree-based models because the habit-score relationship in this data is mostly linear; "
    "this is why the system compares models instead of assuming the most complex one is best.",
    f"Most important factors: {', '.join(top)}. Gender and internet access had very little effect.",
])
story.append(Paragraph("Training output (python train.py)", h2))
out = (f"Training on {bundle['n_train']} rows, testing on {bundle['n_test']} rows<br/>"
       + "<br/>".join(f"{r['Model']:<20} R2={r['R²']:.3f} MAE={r['MAE']:.2f} CV_R2={r['CV R²']:.3f}"
                      for _, r in rt.iterrows())
       + f"<br/>-&gt; selected regressor: {bundle['best_reg']}<br/>"
       + "<br/>".join(f"{r['Model']:<20} Acc={r['Accuracy']:.3f} AUC={r['ROC AUC']:.3f}" for _, r in ct.iterrows())
       + f"<br/>-&gt; selected classifier: {bundle['best_cls']}<br/>"
       f"Saved model version {meta['version']} to models/model.joblib")
story.append(Paragraph(out.replace(" ", "&nbsp;"), code))

# ---------------------------------------------------------------- 6 screenshots
story.append(PageBreak())
story.append(Paragraph("6. Screenshots of the Working Application", h1))
story.append(Paragraph(
    "The application is started by double-clicking <b>START_APP.bat</b>, which starts the REST API and opens "
    "the web app at http://localhost:8501. The top navigation bar gives access to every module; the sidebar "
    "shows live system status (model version, accuracy, API status).", body))
story.append(Spacer(1, 8))
SHOTS_LIST = [
    ("01_dashboard.png", "Figure 1 - Dashboard: class KPIs, risk distribution, scores by class group, students "
                         "needing attention and recent activity."),
    ("02_predict_average.png", "Figure 2 - Predict (average student): score 61.1, grade D, 62% pass chance, "
                               "Medium risk, with the 'Why this prediction?' waterfall explanation."),
    ("03_predict_at_risk_action_plan.png", "Figure 3 - Predict (at-risk student): predicted Fail, High risk, and "
                                           "the personal action plan ranked by expected marks gained."),
    ("04_scenario_studio.png", "Figure 4 - Scenario Studio: compare current vs planned habits and explore one "
                               "factor across its range."),
    ("05_student_records.png", "Figure 5 - Student records: search, filters, records table and student detail "
                               "panel with PDF report, re-assess and delete."),
    ("06_batch_upload.png", "Figure 6 - Batch upload: a whole class scored from a CSV file with risk levels and "
                            "score distribution."),
    ("07_analytics.png", "Figure 7 - Analytics: interactive filters and charts over the training dataset."),
    ("08_model_comparison.png", "Figure 8 - Model monitoring: comparison of all regression and classification "
                                "models with cross-validation."),
    ("09_model_diagnostics.png", "Figure 9 - Model diagnostics: feature importance, ROC curve, actual vs "
                                 "predicted, error distribution and confusion matrix."),
    ("10_rest_api.png", "Figure 10 - REST API page: endpoints, code examples and a live request tester."),
    ("11_about.png", "Figure 11 - About page: problem statement, ML approach, architecture and technology stack."),
]
for i, (fname, caption) in enumerate(SHOTS_LIST):
    if not (SHOTS / fname).exists():
        print("missing screenshot:", fname)
        continue
    story += shot(fname, caption, 20 * cm if i == 0 else 22.5 * cm)

# ---------------------------------------------------------------- 7 testing
story.append(PageBreak())
story.append(Paragraph("7. Testing", h1))
story.append(Paragraph(
    "The project includes an automated test suite (<b>python -m pytest</b>) that runs without a browser:", body))
story += bullets([
    "<b>Data tests</b> - dataset shape, value ranges, reproducibility and CSV validation/cleaning.",
    "<b>Model tests</b> - minimum quality thresholds (R², accuracy), known predictions, monotonic effect of "
    "study hours, explanations adding up exactly, action plan, grades and risk bands.",
    "<b>Database and PDF tests</b> - create, update, history, delete and report generation.",
    "<b>API tests</b> - every endpoint, batch prediction and rejection of invalid input (HTTP 422).",
    "<b>UI tests</b> - every page renders without errors (Streamlit AppTest), plus end-to-end flows: save a "
    "prediction, edit a student, delete, save a batch and retrain the model.",
])
story.append(Spacer(1, 4))
story.append(Paragraph("All tests pass.", body))

# ---------------------------------------------------------------- 8 how to run
story.append(Paragraph("8. How to Run", h1))
story.append(Paragraph("Easiest: double-click <b>START_APP.bat</b>. Manually (in a terminal in the project folder):",
                       body))
story.append(Spacer(1, 6))
story.append(Paragraph(
    "python -m pip install -r requirements.txt<br/>"
    "python train.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
    "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# optional: retrain and print metrics<br/>"
    "python -m uvicorn api:app --port 8000 &nbsp;# REST API, docs at http://127.0.0.1:8000/docs<br/>"
    "python -m streamlit run app.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# web app at http://localhost:8501<br/>"
    "python -m pytest &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
    "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# run all tests", code))

# ---------------------------------------------------------------- 9 conclusion
story.append(Paragraph("9. Conclusion", h1))
story.append(Paragraph(
    "EduPredict delivers a complete, tested machine-learning product that predicts student performance with "
    f"good accuracy (R² {best_r['R²']:.2f}, Pass/Fail accuracy {best_c['Accuracy']:.0%}, ROC AUC "
    f"{best_c['ROC AUC']:.2f}), explains every prediction, and turns it into a concrete action plan. The web "
    "interface makes it usable by teachers, the REST API makes it usable by other systems, and the records "
    "database and PDF reports support follow-up over time.", body))
story.append(Paragraph("Future scope", h2))
story += bullets([
    "Train on real, anonymised student records from the college.",
    "Add subject-wise marks, mid-term results and well-being indicators.",
    "User accounts with teacher / student roles and authentication.",
    "Cloud deployment (Docker, Streamlit Community Cloud) and scheduled automatic retraining.",
    "Early-warning e-mail alerts when a student's risk level rises.",
])


def page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "EduPredict - Student Performance Prediction System - Project Report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.8 * cm, bottomMargin=2 * cm,
                  title="EduPredict - Student Performance Prediction System - Project Report").build(
    story, onFirstPage=page_footer, onLaterPages=page_footer)
print("Saved", OUT)
```

### 3.35 `README.md`

````markdown
# 🎓 EduPredict — Student Performance Prediction System

**Predict · Explain · Act.** EduPredict is an end-to-end machine-learning application that predicts a student's
**final exam score**, **grade**, **Pass/Fail outcome** and **risk level** early. It explains *why* each prediction
was made and recommends the actions that would help most, so teachers can support students before it is too late.

> AI / Machine Learning project · Suggested topic 2 (ML: Student Performance Prediction System)

![Dashboard](screenshots/01_dashboard.png)

---

## ✨ Features

| Module | What it does |
|---|---|
| **Dashboard** | Class KPIs, risk distribution, scores by class group, students needing attention, recent activity |
| **Predict** | Live prediction with a score gauge, grade, pass chance and risk, plus quick demo profiles |
| **Explainable AI** | A waterfall chart of the marks each factor adds or removes. The contributions add up exactly to the prediction |
| **Action plan** | Habit changes ranked by expected marks gained, plus a sensitivity (tornado) chart |
| **Scenario Studio** | Change a student's habits with sliders and compare current vs scenario. Explore one factor across its range |
| **Student records** | SQLite database with search and filters, history, re-assess, re-score, delete, CSV export and a **PDF report** per student |
| **Batch upload** | Score a whole class from a CSV, with validation and a template. Download the results or save them all |
| **Analytics** | Interactive filters and charts over the 1,000-student dataset |
| **Model monitoring** | Model comparison, ROC, residuals, confusion matrix, a model card and **one-click retraining** with versioning |
| **REST API** | FastAPI endpoints `/predict`, `/predict/batch`, `/explain`, `/model`, `/schema` and `/health`, with OpenAPI docs |

## 📊 Results (unseen test set, 200 students)

| Task | Selected model | Score |
|---|---|---|
| Final score (regression) | Ridge Regression | **R² 0.776**, MAE 3.43 marks, 5-fold CV R² 0.808 ± 0.022 |
| Pass / Fail (classification) | Logistic Regression | **Accuracy 83.5 %**, ROC AUC 0.918, 5-fold CV accuracy 86.6 % |

Four regressors (Linear, Ridge, Random Forest, Gradient Boosting) and three classifiers (Logistic Regression,
Random Forest, Gradient Boosting) are compared. The best model of each type is selected automatically.

## 🚀 Quick start (Windows)

Double-click **`START_APP.bat`**. It installs the libraries, starts the REST API and opens the web app at
<http://localhost:8501>.

To start it manually, open a terminal in the project folder (Python 3.10+):

```powershell
python -m pip install -r requirements.txt
python -m uvicorn api:app --port 8000          # REST API  → http://127.0.0.1:8000/docs
python -m streamlit run app.py                 # Web app   → http://localhost:8501
```

The web app also works without the API; the sidebar then shows "API offline".

Optional commands:

```powershell
python train.py               # retrain, print the metrics and save a new model version
python generate_dataset.py    # re-create student_performance.csv (fixed seed, same data)
python -m pytest              # run the full test suite
```

## 🏗️ Architecture

```
student_performance.csv ──► core/data.py (load · validate)
                                   │
            core/ml.py (train · compare · select · explain · action plan) ──► models/ (versioned registry)
                                   │
        ┌──────────────────────────┼───────────────────────────┐
 Streamlit web app           FastAPI REST API              train.py CLI
 (app.py + views/)             (api.py)                    (retraining)
        │
 core/db.py (SQLite records) · core/report.py (PDF reports)
```

```
├── app.py                 Streamlit entry point (navigation, theme, sidebar status)
├── views/                 One file per page (dashboard, predict, scenarios, students, batch, analytics, model, api_docs, about)
├── core/
│   ├── config.py          Paths, constants, feature definitions, risk & grade bands, logging
│   ├── data.py            Dataset generation, loading and CSV validation
│   ├── ml.py              Pipelines, model comparison, registry, prediction, explanations, action plan
│   ├── db.py              SQLite student records & prediction history
│   ├── report.py          Per-student PDF report (ReportLab)
│   └── ui.py              Design system: CSS, Plotly theme, KPI cards, gauge, input form
├── api.py                 FastAPI REST API
├── train.py               Command-line training
├── tests/                 pytest suite (data, ML, DB, PDF, API, every UI page, end-to-end flows)
├── tools/                 Screenshot capture and report builder
├── student_performance.csv
├── requirements.txt
├── START_APP.bat
└── Project_Report.pdf
```

## 🧠 Machine-learning approach

1. **Data:** 1,000 students with 11 features: study hours, attendance, previous score, assignments, sleep, age,
   gender, parent education, tutoring, internet access and extracurricular activities. The data is synthetic and
   reproducible (fixed seed). Pass mark is 60; the pass rate is 64 %.
2. **Preprocessing:** `StandardScaler` for numeric features and `OneHotEncoder` for categorical features, inside a
   `ColumnTransformer` + `Pipeline`.
3. **Validation:** stratified 80/20 split plus 5-fold cross-validation.
4. **Explainability:** each factor's contribution is `(value − average) × coefficient` from the linear model, plus a
   baseline. This is exact, not an approximation.
5. **Risk bands** are based on pass probability: Low ≥ 75 %, Medium 40–75 %, High < 40 %.
   **Grades:** A ≥ 85, B ≥ 75, C ≥ 65, D ≥ 60, F < 60.

## 🔌 REST API example

```python
import requests
student = {"study_hours_per_week": 15, "attendance_percent": 85, "previous_exam_score": 65,
           "assignments_completed": 6, "sleep_hours": 7, "age": 19, "gender": "Male",
           "parent_education": "High School", "tutoring": "No", "internet_access": "Yes",
           "extracurricular": "No"}
print(requests.post("http://127.0.0.1:8000/predict", json=student).json())
# {'predicted_score': 61.1, 'predicted_grade': 'D', 'predicted_result': 'Pass', 'pass_probability': 0.6212, 'risk_level': 'Medium'}
```

## 🧪 Testing

```powershell
python -m pytest
```

The tests cover:

- dataset reproducibility and validation;
- model-quality thresholds and known predictions;
- explanations adding up exactly;
- database and PDF generation;
- every API endpoint, including rejection of invalid input;
- every UI page rendering without errors;
- end-to-end flows: save, edit, delete, batch save and retrain.

## 🛠️ Tech stack

Python · Pandas · NumPy · scikit-learn · Streamlit · Plotly · FastAPI · Uvicorn · Pydantic · SQLite · ReportLab · pytest

---

*Educational project. Predictions support, and do not replace, a teacher's professional judgement.*
````

## 4. Install, train, test

Run in the project folder:

```powershell
python -m pip install -r requirements.txt
python train.py
python -m pytest
```

- `python train.py` creates `student_performance.csv` if missing, prints both comparison tables, selects
  Ridge Regression and Logistic Regression and saves `models/model.joblib` + `models/metadata.json`.
- `python -m pytest` must report **all tests passed**. If something fails, fix the cause (usually a typo while
  copying a file) — never weaken or delete a test.

## 5. Run

Double-click `START_APP.bat`, or:

```powershell
python -m uvicorn api:app --port 8000
python -m streamlit run app.py
```

Open http://localhost:8501. The sidebar must show "REST API online" when the API runs. Check every page in the top
navigation: Dashboard (30 demo students are seeded on first start), Predict (try the "At risk" quick profile and the
three result tabs), Scenario Studio, Students (click a row; PDF report, edit, delete), Batch Upload (sample toggle),
Analytics, Model (three tabs), API (send a live request) and About. API docs: http://127.0.0.1:8000/docs.

## 6. Screenshots and project report (optional)

With the app (and API) running:

```powershell
python -m pip install playwright
python tools/take_screenshots.py screenshots
python tools/make_report.py .
```

The screenshot tool uses the installed Microsoft Edge (or Chrome) — no browser download needed. The report builder
writes `Project_Report.pdf` (cover with blank name / roll number / college / GitHub fields to fill in by hand).

## 7. Definition of done

- [ ] All files created exactly as given; `python -m pytest` → all passed.
- [ ] `python train.py` metrics match section 0 (± 0.01).
- [ ] Web app opens with no error on any page; API `/health` returns `"status": "ok"`.
- [ ] Screenshots captured and `Project_Report.pdf` generated (if section 6 was run).
