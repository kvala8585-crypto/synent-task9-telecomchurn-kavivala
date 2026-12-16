"""Streamlit interface for the Telecom Customer Churn Prediction model."""
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "churn_pipeline.joblib"
SCHEMA_PATH = BASE_DIR / "artifacts" / "input_schema.json"
METRICS_PATH = BASE_DIR / "reports" / "model_metrics.json"

st.set_page_config(
    page_title="Telecom Churn Predictor",
    page_icon="📱",
    layout="wide"
)


@st.cache_resource
def load_assets():
    if not MODEL_PATH.exists() or not SCHEMA_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. First run `python main.py` in the project folder."
        )
    model = joblib.load(MODEL_PATH)
    schema = json.loads(SCHEMA_PATH.read_text())
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    return model, schema, metrics


try:
    model, schema, metrics = load_assets()
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.title("📱 Telecom Customer Churn Prediction")
st.write(
    "Enter customer information to estimate the likelihood that the customer "
    "may leave the telecom service."
)

with st.sidebar:
    st.header("About this project")
    st.write("End-to-end machine learning application built with Python, scikit-learn and Streamlit.")
    st.caption("Prediction is a model estimate, not a guarantee of customer behaviour.")
    if metrics:
        st.subheader("Model evaluation")
        st.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
        st.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
        st.metric("Recall", f"{metrics.get('recall', 0):.3f}")

# Provide a short common-input section first. All remaining features are editable
# in the advanced section; untouched values use training-data median/mode defaults.
priority_features = [
    "MonthlyRevenue", "MonthlyMinutes", "TotalRecurringCharge",
    "OverageMinutes", "RoamingCalls", "MonthsInService",
    "CurrentEquipmentDays", "CustomerCareCalls", "Handsets",
    "HandsetWebCapable", "CreditRating", "MaritalStatus",
    "PrizmCode", "Occupation", "MadeCallToRetentionTeam"
]
all_features = schema["numeric_features"] + schema["categorical_features"]
priority_features = [c for c in priority_features if c in all_features]
other_features = [c for c in all_features if c not in priority_features]

def render_feature(col):
    if col in schema["numeric_features"]:
        default = float(schema.get("numeric_defaults", {}).get(col, 0.0))
        return st.number_input(
            col.replace("_", " "),
            value=default,
            help="Default value is the training dataset median. Change it to match the customer."
        )
    options = schema.get("categorical_options", {}).get(col, [])
    default = schema.get("categorical_defaults", {}).get(col, "Unknown")
    if default not in options:
        options = [default] + options
    if not options:
        options = ["Unknown"]
    return st.selectbox(
        col.replace("_", " "),
        options=options,
        index=options.index(default) if default in options else 0
    )

input_values = {}
with st.form("customer_prediction_form"):
    st.subheader("Customer information")
    st.caption("The main customer fields are shown below. Other model features can be adjusted under Advanced customer details.")
    columns = st.columns(3)
    for index, feature in enumerate(priority_features):
        with columns[index % 3]:
            input_values[feature] = render_feature(feature)

    with st.expander("Advanced customer details (optional)"):
        st.caption("All remaining model features are included. Defaults are based on the training data.")
        columns = st.columns(3)
        for index, feature in enumerate(other_features):
            with columns[index % 3]:
                input_values[feature] = render_feature(feature)

    submitted = st.form_submit_button("Predict customer churn", type="primary", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([input_values]).reindex(columns=all_features)
    probability = float(model.predict_proba(input_df)[0, 1])
    prediction = "Yes" if probability >= 0.5 else "No"

    st.divider()
    st.subheader("Prediction result")
    result_col, probability_col = st.columns(2)
    with result_col:
        if prediction == "Yes":
            st.error("Higher churn risk — model predicts the customer may churn.")
        else:
            st.success("Lower churn risk — model predicts the customer is likely to stay.")
        st.metric("Predicted churn", prediction)
    with probability_col:
        st.metric("Churn probability", f"{probability:.1%}")
        st.progress(probability)
    st.info(
        "Interpretation: the probability is the model's estimated likelihood of churn. "
        "A business team should combine this score with customer context before taking action."
    )
