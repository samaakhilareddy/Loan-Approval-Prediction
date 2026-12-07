
import streamlit as st
import pandas as pd
import joblib

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# Page configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# Application title
st.title("🏦 Loan Approval Prediction")
st.write("Enter the applicant details to predict loan approval status.")

st.divider()

# Input form
with st.form("loan_prediction_form"):

    st.subheader("Applicant Details")

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    self_employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )

    no_of_dependents = st.number_input(
        "Number of Dependents",
        min_value=0,
        max_value=10,
        value=1,
        step=1
    )

    st.subheader("Financial Details")

    income_annum = st.number_input(
        "Annual Income",
        min_value=0,
        value=500000,
        step=50000
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0,
        value=1000000,
        step=50000
    )

    loan_term = st.number_input(
        "Loan Term (Years)",
        min_value=1,
        max_value=30,
        value=10
    )

    cibil_score = st.number_input(
        "CIBIL Score",
        min_value=300,
        max_value=900,
        value=700
    )

    st.subheader("Asset Details")

    residential_assets_value = st.number_input(
        "Residential Assets Value",
        min_value=0,
        value=500000
    )

    commercial_assets_value = st.number_input(
        "Commercial Assets Value",
        min_value=0,
        value=300000
    )

    luxury_assets_value = st.number_input(
        "Luxury Assets Value",
        min_value=0,
        value=200000
    )

    bank_asset_value = st.number_input(
        "Bank Asset Value",
        min_value=0,
        value=100000
    )

    submit = st.form_submit_button(
        "Predict Loan Status",
        use_container_width=True
    )

# Prediction
if submit:

    input_data = pd.DataFrame({
        "education": [education],
        "self_employed": [self_employed],
        "income_annum": [income_annum],
        "loan_amount": [loan_amount],
        "loan_term": [loan_term],
        "cibil_score": [cibil_score],
        "residential_assets_value": [residential_assets_value],
        "commercial_assets_value": [commercial_assets_value],
        "luxury_assets_value": [luxury_assets_value],
        "bank_asset_value": [bank_asset_value],
        "no_of_dependents": [no_of_dependents]
    })

    try:
        prediction = model.predict(input_data)[0]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == "Approved":
            st.success("🎉 Loan Approved!")
            st.write("The model predicts that the loan application will be approved.")

        else:
            st.error("❌ Loan Rejected")
            st.write("The model predicts that the loan application will be rejected.")

    except Exception as e:
        st.error(f"Prediction Error: {e}")
