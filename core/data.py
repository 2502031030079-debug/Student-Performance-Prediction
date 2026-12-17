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
