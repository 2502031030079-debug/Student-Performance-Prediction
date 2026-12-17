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
