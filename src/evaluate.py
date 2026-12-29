import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)

from src.config import METADATA_PATH, MODEL_PATH, MODELS_DIR
from src.preprocess import get_splits


def main():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Run `python -m src.train` first.")

    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    threshold = float(metadata["threshold"])

    _, X_test, _, y_test = get_splits(test_size=0.2)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    pr_auc = average_precision_score(y_test, probs)
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (
        precisions[:-1] + recalls[:-1] + 1e-12
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # 1. Precision-Recall Curve
    axes[0].plot(recalls, precisions, linewidth=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[0].set_title("Precision-Recall Curve")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # 2. Confusion Matrix at Tuned Threshold
    cm = confusion_matrix(y_test, preds)
    ConfusionMatrixDisplay(cm, display_labels=["Legit", "Fraud"]).plot(
        ax=axes[1], colorbar=False, cmap="Blues"
    )
    axes[1].set_title(f"Confusion Matrix (thr={threshold:.3f})")

    # 3. Threshold Trade-off
    axes[2].plot(thresholds, precisions[:-1], label="Precision")
    axes[2].plot(thresholds, recalls[:-1], label="Recall")
    axes[2].plot(thresholds, f1_scores, label="F1", linestyle="--")
    axes[2].axvline(threshold, color="red", linestyle=":", label=f"Best ({threshold:.3f})")
    axes[2].set_title("Metrics vs. Threshold")
    axes[2].set_xlabel("Decision Threshold")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    out_path = MODELS_DIR / "evaluation_plots.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved evaluation plots to {out_path}")


if __name__ == "__main__":
    main()