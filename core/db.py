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
