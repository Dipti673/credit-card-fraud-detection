import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.config import FEATURE_COLS, METADATA_PATH, MODEL_PATH

app = FastAPI(title="Credit Card Fraud Detection API", version="1.0.0")


class Transaction(BaseModel):
    Time: float = 0.0
    V1: float = -1.3598
    V2: float = -0.0728
    V3: float = 2.5363
    V4: float = 1.3782
    V5: float = -0.3383
    V6: float = 0.4624
    V7: float = 0.2396
    V8: float = 0.0987
    V9: float = 0.3638
    V10: float = 0.0908
    V11: float = -0.5516
    V12: float = -0.6178
    V13: float = -0.9914
    V14: float = -0.3112
    V15: float = 1.4682
    V16: float = -0.4704
    V17: float = 0.2080
    V18: float = 0.0258
    V19: float = 0.4040
    V20: float = 0.2514
    V21: float = -0.0183
    V22: float = 0.2778
    V23: float = -0.1105
    V24: float = 0.0669
    V25: float = 0.1285
    V26: float = -0.1891
    V27: float = 0.1336
    V28: float = -0.0211
    Amount: float = 149.62


model = None
threshold = 0.5


@app.on_event("startup")
def load_artifacts():
    global model, threshold
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise RuntimeError("Model artifacts missing. Run `python -m src.train` first.")
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    threshold = float(metadata["threshold"])


@app.get("/")
def root():
    return {"message": "Fraud Detection API is running. Visit /docs to test."}


@app.get("/health")
def health():
    return {"status": "ok", "threshold": threshold}


@app.post("/predict")
def predict(tx: Transaction):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    df = pd.DataFrame([tx.model_dump()])[FEATURE_COLS]
    prob = float(model.predict_proba(df)[0, 1])
    return {
        "fraud_probability": round(prob, 6),
        "is_fraud": prob >= threshold,
        "threshold_used": round(threshold, 4),
    }