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
