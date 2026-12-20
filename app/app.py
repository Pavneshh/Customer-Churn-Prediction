
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction System")
st.caption("AI-powered customer retention and churn risk analysis")

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_churn_model_v2.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    bundle = load_model()
    model = bundle["pipeline"]
    threshold = bundle["threshold"]
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# -------------------------------------------------
# CUSTOMER INPUT FORM
# -------------------------------------------------

st.header("Customer Information")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["0", "1"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (Months)", 0, 72, 12)
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

    with col2:
        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    with col3:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=200.0,
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=100000.0,
            value=float(tenure * monthly_charges)
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------

if submitted:

    if tenure == 0:
        total_charges = 0.0

    services = [
        phone,
        multiple_lines,
        online_security,
        online_backup,
        device_protection,
        tech_support,
        streaming_tv,
        streaming_movies
    ]

    service_count = sum(value == "Yes" for value in services)

    tenure_group = pd.cut(
        pd.Series([tenure]),
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-72 Months"
        ]
    ).iloc[0]

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "ServiceCount": service_count,
        "TenureGroup": tenure_group
    }])

    probability = model.predict_proba(customer)[0][1]
    prediction = int(probability >= threshold)

    st.divider()
    st.header("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

    with col2:
        if prediction == 1:
            st.error("High Churn Alert: Customer predicted to churn")
        else:
            st.success("Customer predicted to stay")

    if probability >= 0.60:
        risk = "High"
    elif probability >= 0.30:
        risk = "Medium"
    else:
        risk = "Low"

    st.subheader(f"Risk Category: {risk}")

    # -------------------------------------------------
    # RETENTION RECOMMENDATIONS
    # -------------------------------------------------

    st.subheader("Suggested Retention Actions")

    recommendations = []

    if contract == "Month-to-month":
        recommendations.append(
            "Offer an attractive one-year contract upgrade."
        )

    if tenure <= 12:
        recommendations.append(
            "Provide an onboarding offer or early loyalty benefit."
        )

    if tech_support == "No" and internet != "No":
        recommendations.append(
            "Offer a technical support trial or assistance package."
        )

    if payment == "Electronic check":
        recommendations.append(
            "Encourage automatic payment options for convenience."
        )

    if monthly_charges >= 80:
        recommendations.append(
            "Review pricing and offer a suitable service bundle."
        )

    if not recommendations:
        recommendations.append(
            "Continue regular engagement and loyalty communication."
        )

    for recommendation in recommendations:
        st.write("•", recommendation)

    st.caption(
        "Recommendations are rule-based suggestions, not guaranteed outcomes."
    )

st.divider()
st.caption(
    f"Model: {bundle['model_name']} | "
    f"Decision threshold: {threshold:.3f}"
)