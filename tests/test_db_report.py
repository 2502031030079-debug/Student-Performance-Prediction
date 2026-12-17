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
