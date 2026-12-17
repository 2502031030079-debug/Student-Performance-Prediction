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
