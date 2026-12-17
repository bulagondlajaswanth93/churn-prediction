"""Streamlit app for the churn model.  Run:  streamlit run app.py"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = Path("model")
DATA_PATH = Path("data/Telco-Customer-Churn.csv")

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "churn_model.joblib")


@st.cache_data
def load_reference():
    return pd.read_csv(DATA_PATH).drop(columns=["customerID", "Churn"])


def risk_band(p: float) -> str:
    return "High" if p >= 0.6 else "Medium" if p >= 0.35 else "Low"


def explain(row: pd.Series, p: float) -> list[str]:
    """Simple rule-based reasons, based on the top drivers found in training."""
    reasons = []
    if row["Contract"] == "Month-to-month":
        reasons.append("Month-to-month contract: customers can leave anytime")
    if row["tenure"] < 12:
        reasons.append("Short tenure (under 12 months)")
    if row["InternetService"] == "Fiber optic":
        reasons.append("Fiber optic plan: higher churn historically")
    if row["OnlineSecurity"] == "No" and row["InternetService"] != "No":
        reasons.append("No online security add-on")
    if row["TechSupport"] == "No" and row["InternetService"] != "No":
        reasons.append("No tech support add-on")
    return reasons or ["No major risk factors from the top drivers"]


model = load_model()
ref = load_reference()
metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
importance = pd.read_csv(MODEL_DIR / "feature_importance.csv")

st.title("📉 Customer Churn Predictor")
st.caption("Telco customer data · Scikit-learn pipeline · "
           f"best model: {metrics['best_model']}")

tab1, tab2, tab3 = st.tabs(["Single customer", "Batch scoring (CSV)", "Model performance"])

# ---------- Tab 1: single prediction ----------
with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = c1.selectbox("Gender", ["Female", "Male"])
        senior = c1.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = c1.selectbox("Partner", ["Yes", "No"])
        dependents = c1.selectbox("Dependents", ["Yes", "No"])
        tenure = c1.slider("Tenure (months)", 0, 72, 12)
    with c2:
        phone = c2.selectbox("Phone service", ["Yes", "No"])
        multi = c2.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = c2.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        no_net = "No internet service"
        opts = ["Yes", "No"] if internet != "No" else [no_net]
        security = c2.selectbox("Online security", opts)
        backup = c2.selectbox("Online backup", opts)
    with c3:
        protection = c3.selectbox("Device protection", opts)
        support = c3.selectbox("Tech support", opts)
        tv = c3.selectbox("Streaming TV", opts)
        movies = c3.selectbox("Streaming movies", opts)
        contract = c3.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    d1, d2, d3 = st.columns(3)
    paperless = d1.selectbox("Paperless billing", ["Yes", "No"])
    payment = d2.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = d3.number_input("Monthly charges", 0.0, 200.0, 70.0, step=1.0)
    total = monthly * tenure

    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multi,
        "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
        "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
    }])[ref.columns]

    if st.button("Predict churn risk", type="primary"):
        p = float(model.predict_proba(row)[:, 1][0])
        m1, m2 = st.columns(2)
        m1.metric("Churn probability", f"{p:.0%}")
        m2.metric("Risk level", risk_band(p))
        st.progress(min(p, 1.0))
        st.subheader("Why this customer may be at risk")
        for r in explain(row.iloc[0], p):
            st.write(f"• {r}")
        if risk_band(p) == "High":
            st.info("Suggested action: offer a discounted 1-year contract or a bundled "
                    "security/support add-on.")

# ---------- Tab 2: batch scoring ----------
with tab2:
    st.write("Upload a CSV with the same columns as the training data "
             "(`customerID` is optional; `Churn` is ignored).")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        df = pd.read_csv(file)
        missing = [c for c in ref.columns if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            X = df[ref.columns].copy()
            X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
            df["churn_probability"] = model.predict_proba(X)[:, 1].round(3)
            df["risk_level"] = df["churn_probability"].map(risk_band)
            st.write(df["risk_level"].value_counts().rename("customers").to_frame())
            st.dataframe(df.sort_values("churn_probability", ascending=False), height=350)
            st.download_button("Download scored CSV", df.to_csv(index=False).encode(),
                               "scored_customers.csv", "text/csv")

# ---------- Tab 3: performance ----------
with tab3:
    res = pd.DataFrame(metrics["results"]).T.drop(columns=["best_params"])
    st.subheader("Model comparison (held-out 20% test set)")
    st.dataframe(res.astype(float).style.format("{:.3f}"))
    st.caption(f"Baseline churn rate in data: {metrics['churn_rate']:.1%}. "
               "Recall is prioritised: missing a churner costs more than a wasted offer.")
    st.subheader("What drives churn (permutation importance)")
    st.bar_chart(importance.set_index("feature")["importance"].head(8))
