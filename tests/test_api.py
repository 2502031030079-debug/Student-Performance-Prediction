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
