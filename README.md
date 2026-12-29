# Real-Time Credit Card Fraud Detection API

End-to-end machine learning system that detects fraudulent credit card transactions in real time. Built as a modular Python repository with a leak-free scikit-learn + XGBoost pipeline, Optuna hyperparameter tuning, MLflow experiment tracking, FastAPI serving, a Streamlit risk-scoring UI, Docker containerization, and GitHub Actions CI.

## Live Demo
- **UI (Streamlit):** https://credit-card-fraud-detection-ykuhpczxhiddrxaan8tjw2.streamlit.app/
- **API (FastAPI / Swagger docs):** https://credit-card-fraud-detection-8wtf.onrender.com/docs

*(Note: the Render free tier sleeps after inactivity, so the first prediction can take ~30–60 seconds while the container wakes up.)*

## Why This Isn't a Basic Accuracy Project
Using the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 transactions, **0.172% fraud**), a naive model that predicts "legitimate" for every row achieves **99.83% accuracy** while catching zero frauds.

Instead, this project:
- Handles extreme class imbalance with XGBoost `scale_pos_weight`.
- Prevents data leakage by fitting `RobustScaler` (`Time`, `Amount`) strictly inside a `ColumnTransformer` + `Pipeline`.
- Optimizes **PR-AUC** (`average_precision`) with **Optuna** across stratified cross-validation folds.
- Tunes the decision threshold on **out-of-fold predictions** (maximizing F1) rather than defaulting to `0.50`.
- Evaluates on a **time-based (temporal) split** (train on past transactions, test on future transactions) to avoid random-split optimism.

## Results

| Split Strategy | Test PR-AUC | Test ROC-AUC | Tuned Threshold |
| :--- | :---: | :---: | :---: |
| Random stratified split (80/20) | 0.8728 | 0.9786 | 0.7846 |
| **Time-based split (chronological 80/20)** | **0.7964** | **0.9811** | **0.7986** |

**Temporal Test Set — Fraud Class (`1`, 75 fraud / 56,887 legitimate transactions):**
- **Precision:** `0.9180`
- **Recall:** `0.7467` (56 of 75 frauds caught)
- **F1-score:** `0.8235`
- **Out-of-Fold F1 (CV):** `0.8758`

*(Overall accuracy is `0.9996`, but ignored as a primary metric due to extreme class imbalance.)*

## Tech Stack
- **ML & Tuning:** Python 3.11, pandas, scikit-learn, XGBoost, Optuna, Matplotlib
- **Tracking:** MLflow (local experiment dashboard)
- **Serving & UI:** FastAPI, Pydantic, Uvicorn, Streamlit
- **Testing & Ops:** pytest, httpx, Docker, GitHub Actions CI

## Project Structure
```text
├── .github/workflows/ci.yml   # Runs unit tests on every push
├── app/
│   ├── main.py                # FastAPI /health and /predict endpoints
│   └── ui.py                  # Streamlit interactive fraud scorer
├── src/
│   ├── config.py              # Paths, features, constants
│   ├── preprocess.py          # Temporal split & leak-free preprocessor
│   ├── train.py               # Optuna tuning, OOF threshold tuning, MLflow logging
│   └── evaluate.py            # PR curve, confusion matrix & threshold plots
├── tests/
│   └── test_api.py            # pytest API & pipeline checks
├── Dockerfile
├── .dockerignore
├── .gitignore
└── requirements.txt