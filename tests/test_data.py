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
