import streamlit as st
import pandas as pd
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================


@st.cache_resource
def load_model():
    return joblib.load("models/churn_model.pkl")


model = load_model()

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    border: 1px solid rgba(128, 128, 128, 0.2);
    padding: 18px;
    border-radius: 12px;
}

div.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 3rem;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.title("📊 Customer Churn Prediction Dashboard")

st.markdown(
    """
    Predict customer churn probability using a Machine Learning model
    and identify customers who may require retention strategies.
    """
)

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Customer Profile")
st.sidebar.markdown("Enter the customer's details below.")

# ==========================================
# CUSTOMER INPUTS
# ==========================================

st.header("👤 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:

    gender = st.selectbox("Gender", ["Male", "Female"])

    SeniorCitizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    Partner = st.selectbox("Partner", ["Yes", "No"])

    Dependents = st.selectbox("Dependents", ["Yes", "No"])

    tenure = st.slider(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

with col2:

    PhoneService = st.selectbox("Phone Service", ["Yes", "No"])

    MultipleLines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    InternetService = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    OnlineSecurity = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    OnlineBackup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    DeviceProtection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

with col3:

    TechSupport = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    StreamingTV = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    StreamingMovies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    Contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    PaperlessBilling = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

# ==========================================
# BILLING INFORMATION
# ==========================================

st.divider()

st.header("💰 Billing Information")

col4, col5 = st.columns(2)

with col4:

    MonthlyCharges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=200.0,
        value=70.0,
        step=1.0
    )

with col5:

    TotalCharges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        value=840.0,
        step=10.0
    )

st.divider()

# ==========================================
# PREDICTION
# ==========================================

if st.button("🔍 Analyze Customer Churn Risk"):

    customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }])

    prediction = model.predict(customer_data)[0]

    churn_probability = model.predict_proba(customer_data)[0][1]

    retention_probability = 1 - churn_probability

    # ==========================================
    # RISK CATEGORY
    # ==========================================

    if churn_probability < 0.30:
        risk_category = "Low Risk"
        risk_color = "🟢"
        recommendation = (
            "This customer has a relatively low estimated churn risk. "
            "Continue providing a positive customer experience."
        )

    elif churn_probability < 0.60:
        risk_category = "Medium Risk"
        risk_color = "🟡"
        recommendation = (
            "This customer may benefit from engagement initiatives, "
            "service check-ins, or personalized offers."
        )

    else:
        risk_category = "High Risk"
        risk_color = "🔴"
        recommendation = (
            "Consider proactive retention measures such as personalized "
            "offers, service reviews, or customer support outreach."
        )

    # ==========================================
    # RESULTS
    # ==========================================

    st.divider()

    st.header("📈 Customer Risk Analysis")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:

        st.metric(
            "Predicted Outcome",
            "Churn" if prediction == 1 else "Stay"
        )

    with result_col2:

        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    with result_col3:

        st.metric(
            "Retention Probability",
            f"{retention_probability * 100:.2f}%"
        )

    # ==========================================
    # RISK LEVEL
    # ==========================================

    st.subheader("Risk Classification")

    st.markdown(
        f"## {risk_color} {risk_category}"
    )

    st.progress(float(churn_probability))

    st.caption(
        "The risk categories are based on predefined business thresholds, "
        "not directly learned categories from the model."
    )

    # ==========================================
    # PROBABILITY VISUALIZATION
    # ==========================================

    probability_df = pd.DataFrame({
        "Outcome": ["Churn", "Stay"],
        "Probability": [
            churn_probability,
            retention_probability
        ]
    })

    st.subheader("Probability Distribution")

    st.bar_chart(
        probability_df.set_index("Outcome")
    )

    # ==========================================
    # BUSINESS RECOMMENDATION
    # ==========================================

    st.subheader("💡 Business Recommendation")

    st.info(recommendation)

    # ==========================================
    # CUSTOMER DETAILS
    # ==========================================

    with st.expander("View Customer Input Summary"):

        st.dataframe(
            customer_data,
            use_container_width=True
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Customer Churn Prediction | Machine Learning Portfolio Project"
)
