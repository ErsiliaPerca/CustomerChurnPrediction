import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Load model & scaler
model = load_model("churn_mlp_model.h5")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
st.title("📊 Customer Churn Prediction")
st.write("Completează detaliile clientului pentru predicția de Churn.")

# Exemplu inputuri
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, max_value=1000.0, value=70.0)
TotalCharges = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=1000.0)

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

# Encoding manual
data = {
    "tenure": tenure,
    "MonthlyCharges": MonthlyCharges,
    "TotalCharges": TotalCharges,
    "Contract_One year": 1 if contract=="One year" else 0,
    "Contract_Two year": 1 if contract=="Two year" else 0,
    "InternetService_Fiber optic": 1 if internet_service=="Fiber optic" else 0,
    "InternetService_No": 1 if internet_service=="No" else 0,
    "PaymentMethod_Credit card (automatic)": 1 if payment_method=="Credit card (automatic)" else 0,
    "PaymentMethod_Electronic check": 1 if payment_method=="Electronic check" else 0,
    "PaymentMethod_Mailed check": 1 if payment_method=="Mailed check" else 0
}

input_df = pd.DataFrame([data])

# Aliniere coloane cu modelul
model_features = scaler.feature_names_in_
input_df = input_df.reindex(columns=model_features, fill_value=0)

# Scaling
input_scaled = scaler.transform(input_df)

# Predicție
if st.button("Predict Churn"):
    prob = model.predict(input_scaled)[0][0]
    st.subheader("Prediction Result")
    st.write(f"🔢 Churn Probability: {prob:.2f}")
    if prob >= 0.5:
        st.error("⚠️ Clientul este probabil să plece (Churn).")
    else:
        st.success("✅ Clientul este probabil să rămână.")
