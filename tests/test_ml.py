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
