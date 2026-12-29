import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.config import FEATURE_COLS
from src.preprocess import build_preprocessor


def test_health_endpoint():
    with TestClient(app) as client:
        res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert 0.0 < body["threshold"] < 1.0


def test_predict_endpoint():
    payload = {col: 0.0 for col in FEATURE_COLS}
    payload["Amount"] = 149.62
    with TestClient(app) as client:
        res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)
    assert "threshold_used" in body


def test_predict_rejects_invalid_type():
    payload = {col: 0.0 for col in FEATURE_COLS}
    payload["Amount"] = "not-a-number"
    with TestClient(app) as client:
        res = client.post("/predict", json=payload)
    assert res.status_code == 422


def test_preprocessor_preserves_shape():
    sample = pd.DataFrame([{col: 0.0 for col in FEATURE_COLS} for _ in range(3)])
    sample["Amount"] = [10.0, 50.0, 200.0]
    transformed = build_preprocessor().fit_transform(sample)
    assert transformed.shape == (3, len(FEATURE_COLS))