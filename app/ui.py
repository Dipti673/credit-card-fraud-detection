import requests
import streamlit as st

API_URL = "https://credit-card-fraud-detection-8wtf.onrender.com/predict"

st.set_page_config(page_title="Fraud Risk Scorer", page_icon="🛡️", layout="centered")
st.title("🛡️ Real-Time Credit Card Fraud Scorer")
st.caption("Sends transaction features to your FastAPI `/predict` endpoint.")

col1, col2 = st.columns(2)
with col1:
    amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=149.62, step=10.0)
    time_sec = st.number_input("Time (seconds since first tx)", min_value=0.0, value=0.0, step=60.0)
with col2:
    v14 = st.slider("V14 (top PCA signal)", -20.0, 10.0, -0.31, step=0.1)
    v17 = st.slider("V17 (top PCA signal)", -25.0, 10.0, 0.21, step=0.1)

with st.expander("Adjust other PCA features (V1–V28)"):
    v_vals = {}
    cols = st.columns(4)
    for i in range(1, 29):
        if i in (14, 17):
            continue
        v_vals[f"V{i}"] = cols[(i - 1) % 4].number_input(f"V{i}", value=0.0, format="%.3f")

if st.button("Score Transaction", type="primary", use_container_width=True):
    payload = {"Time": time_sec, "Amount": amount, "V14": v14, "V17": v17, **v_vals}
    try:
        resp = requests.post(API_URL, json=payload, timeout=5)
        resp.raise_for_status()
        result = resp.json()
        prob = result["fraud_probability"]
        thr = result["threshold_used"]

        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("Fraud Probability", f"{prob:.2%}")
        m2.metric("Decision Threshold", f"{thr:.2%}")
        st.progress(min(max(prob, 0.0), 1.0))

        if result["is_fraud"]:
            st.error("⚠️ Flagged as **POTENTIAL FRAUD**")
        else:
            st.success("✅ Looks **LEGITIMATE**")
    except requests.RequestException as exc:
        st.error(f"Could not reach FastAPI at `{API_URL}`: {exc}")