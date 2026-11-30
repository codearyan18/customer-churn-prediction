import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load trained model
model = joblib.load("models/churn_model.pkl")

# Title
st.title("📊 Customer Churn Prediction")
st.markdown(
    "Predict whether a telecom customer is likely to churn using Machine Learning."
)

st.divider()

# Customer information
st.header("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
    Partner = st.selectbox("Partner", ["Yes", "No"])
    Dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)

with col2:
    PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
    MultipleLines = st.selectbox(
        "Multiple Lines", ["Yes", "No", "No phone service"]
    )
    InternetService = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )
    OnlineSecurity = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )
    OnlineBackup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"]
    )
    DeviceProtection = st.selectbox(
        "Device Protection", ["Yes", "No", "No internet service"]
    )

with col3:
    TechSupport = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )
    StreamingTV = st.selectbox(
        "Streaming TV", ["Yes", "No", "No internet service"]
    )
    StreamingMovies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No internet service"]
    )
    Contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

st.divider()

# Charges
st.header("Billing Information")

col4, col5 = st.columns(2)

with col4:
    MonthlyCharges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=200.0,
        value=70.0
    )

with col5:
    TotalCharges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0
    )

st.divider()

# Prediction
if st.button("🔍 Predict Customer Churn", use_container_width=True):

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
    probability = model.predict_proba(customer_data)[0][1]

    st.header("Prediction Result")

    if prediction == 1:
        st.error("⚠️ This customer is predicted to churn.")
    else:
        st.success("✅ This customer is predicted to stay.")

    st.metric(
        label="Churn Probability",
        value=f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "This probability is the model's estimated likelihood of churn, "
        "not a guarantee of the customer's future behavior."
    )
