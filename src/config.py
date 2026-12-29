from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "fraud_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

TARGET_COL = "Class"
SCALE_COLS = ["Time", "Amount"]
FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
RANDOM_STATE = 42