import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler

from src.config import DATA_PATH, FEATURE_COLS, SCALE_COLS, TARGET_COL


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return X, y


def get_splits(test_size: float = 0.2):
    X, y = load_data()
    df = X.copy()
    df[TARGET_COL] = y
    df = df.sort_values("Time").reset_index(drop=True)

    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]
    return X_train, X_test, y_train, y_test


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("scaler", RobustScaler(), SCALE_COLS),
        ],
        remainder="passthrough",
    )