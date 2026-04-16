import streamlit as st
import joblib
import numpy as np

model = joblib.load("fraud_model.pkl")
features = joblib.load("feature_names.pkl")

st.title("💳 Fraud Detection System")

# Input fields
amount = st.number_input("Transaction Amount")
balance = st.number_input("Account Balance")
distance = st.number_input("Transaction Distance")
card_age = st.number_input("Card Age")
daily_count = st.number_input("Daily Transaction Count")
avg_amt = st.number_input("Avg Transaction Amount (7d)")
failed = st.number_input("Failed Transactions (7d)")
ip_flag = st.selectbox("IP Address Flag", [0, 1])
weekend = st.selectbox("Is Weekend", [0, 1])

if st.button("Predict"):
    input_data = {
        "Transaction_Amount": amount,
        "Account_Balance": balance,
        "Transaction_Distance": distance,
        "Card_Age": card_age,
        "Daily_Transaction_Count": daily_count,
        "Avg_Transaction_Amount_7d": avg_amt,
        "Failed_Transaction_Count_7d": failed,
        "IP_Address_Flag": ip_flag,
        "Is_Weekend": weekend
    }

    X = np.array([input_data.get(f, 0) for f in features]).reshape(1, -1)

    prob = model.predict_proba(X)[0][1]
    pred = int(prob > 0.4)

    if pred:
        st.error(f"⚠️ Fraud Detected (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Safe Transaction (Probability: {prob:.2f})")