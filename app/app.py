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
# FEATURE CONFIGURATION
# -------------------------------------------------

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "ServiceCount",
    "TenureGroup"
]

REQUIRED_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]


# -------------------------------------------------
# DATA PREPARATION
# -------------------------------------------------

def prepare_data(df):

    df = df.copy()

    # Remove extra spaces from column names
    df.columns = df.columns.str.strip()

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    # Convert numeric columns
    df["tenure"] = pd.to_numeric(
        df["tenure"], errors="coerce"
    )

    df["MonthlyCharges"] = pd.to_numeric(
        df["MonthlyCharges"], errors="coerce"
    )

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    if df[["tenure", "MonthlyCharges"]].isnull().any().any():
        raise ValueError(
            "Tenure and MonthlyCharges must contain valid numeric values."
        )

    # Handle blank TotalCharges for zero-tenure customers
    df.loc[
        (df["tenure"] == 0) & (df["TotalCharges"].isnull()),
        "TotalCharges"
    ] = 0

    # Convert SeniorCitizen to string
    df["SeniorCitizen"] = pd.to_numeric(
        df["SeniorCitizen"], errors="coerce"
    )

    if df["SeniorCitizen"].isnull().any():
        raise ValueError(
            "SeniorCitizen must contain 0 or 1."
        )

    df["SeniorCitizen"] = (
        df["SeniorCitizen"].astype(int).astype(str)
    )

    # Feature engineering: ServiceCount
    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["ServiceCount"] = sum(
        (df[col].astype(str).str.strip() == "Yes").astype(int)
        for col in service_columns
    )

    # Feature engineering: TenureGroup
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-72 Months"
        ]
    )

    if df["TenureGroup"].isnull().any():
        raise ValueError(
            "Tenure must be between 0 and 72 months."
        )

    return df[FEATURE_COLUMNS]


# -------------------------------------------------
# PREDICTION FUNCTION
# -------------------------------------------------

def predict_customers(input_df):

    probabilities = model.predict_proba(input_df)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = pd.DataFrame({
        "Churn Probability (%)": (
            probabilities * 100
        ).round(2),

        "Churn Prediction": [
            "Yes" if value == 1 else "No"
            for value in predictions
        ],

        "Risk Category": [
            "High" if p >= 0.60
            else "Medium" if p >= 0.30
            else "Low"
            for p in probabilities
        ]
    })

    return results


# -------------------------------------------------
# SINGLE CUSTOMER PREDICTION
# -------------------------------------------------

st.header("Single Customer Prediction")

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


if submitted:

    if tenure == 0:
        total_charges = 0.0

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
        "TotalCharges": total_charges
    }])

    try:
        prepared_customer = prepare_data(customer)
        result = predict_customers(prepared_customer)

        probability = result.iloc[0]["Churn Probability (%)"]
        prediction = result.iloc[0]["Churn Prediction"]
        risk = result.iloc[0]["Risk Category"]

        st.divider()
        st.header("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Churn Probability",
                f"{probability:.2f}%"
            )
            st.progress(float(probability / 100))

        with col2:
            if prediction == "Yes":
                st.error("Customer predicted to churn")
            else:
                st.success("Customer predicted to stay")

        st.subheader(f"Risk Category: {risk}")

        # Retention recommendations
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

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# -------------------------------------------------
# BULK CSV PREDICTION
# -------------------------------------------------

st.divider()
st.header("Bulk Customer Churn Prediction")

st.write(
    "Upload a customer CSV file to predict churn for multiple customers."
)

uploaded_file = st.file_uploader(
    "Upload Customer CSV",
    type=["csv"],
    key="bulk_csv"
)

if uploaded_file is not None:

    try:
        raw_df = pd.read_csv(uploaded_file)

        st.write("Uploaded Dataset Preview")
        st.dataframe(raw_df.head(), use_container_width=True)

        st.write(f"Total customers uploaded: **{len(raw_df)}**")

        if st.button(
            "Run Bulk Prediction",
            use_container_width=True
        ):

            prepared_df = prepare_data(raw_df)
            prediction_results = predict_customers(prepared_df)

            final_results = raw_df.copy()

            final_results["Churn Probability (%)"] = (
                prediction_results["Churn Probability (%)"]
            )

            final_results["Churn Prediction"] = (
                prediction_results["Churn Prediction"]
            )

            final_results["Risk Category"] = (
                prediction_results["Risk Category"]
            )

            st.session_state["bulk_results"] = final_results

    except Exception as e:
        st.error(f"CSV processing failed: {e}")


# -------------------------------------------------
# BULK RESULTS AND RISK ANALYSIS
# -------------------------------------------------

if "bulk_results" in st.session_state:

    results_df = st.session_state["bulk_results"]

    st.divider()
    st.header("Bulk Prediction Results")

    total_customers = len(results_df)

    churn_customers = (
        results_df["Churn Prediction"] == "Yes"
    ).sum()

    staying_customers = (
        results_df["Churn Prediction"] == "No"
    ).sum()

    high_risk = (
        results_df["Risk Category"] == "High"
    ).sum()

    medium_risk = (
        results_df["Risk Category"] == "Medium"
    ).sum()

    low_risk = (
        results_df["Risk Category"] == "Low"
    ).sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", total_customers)
    col2.metric("Predicted Churn", churn_customers)
    col3.metric("Predicted Stay", staying_customers)

    st.subheader("Customer Risk Distribution")

    risk_col1, risk_col2, risk_col3 = st.columns(3)

    risk_col1.metric("High Risk", high_risk)
    risk_col2.metric("Medium Risk", medium_risk)
    risk_col3.metric("Low Risk", low_risk)

    risk_chart = pd.DataFrame({
        "Risk Category": ["High", "Medium", "Low"],
        "Customers": [high_risk, medium_risk, low_risk]
    })

    st.bar_chart(
        risk_chart.set_index("Risk Category")
    )

    st.subheader("Prediction Details")

    st.dataframe(
        results_df,
        use_container_width=True
    )

    # Download results
    csv_data = results_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Prediction Report (CSV)",
        data=csv_data,
        file_name="customer_churn_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )


# -------------------------------------------------
# FOOTER
# -------------------------------------------------

st.divider()

st.caption(
    f"Model: {bundle['model_name']} | "
    f"Decision threshold: {threshold:.3f}"
)

st.caption(
    "Risk categories are illustrative probability bands. "
    "Model probabilities are not calibrated. "
    "Retention recommendations are rule-based."
)