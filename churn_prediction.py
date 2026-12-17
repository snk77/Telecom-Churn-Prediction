import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

data = {
    "tenure_months": list([2, 24, 1, 36, 3, 18, 48, 12, 4, 30]),
    "monthly_charges": list([85.0, 55.0, 95.0, 45.0, 90.0, 60.0, 40.0, 65.0, 88.0, 50.0]),
    "contract_type": list([0, 1, 0, 2, 0, 1, 2, 1, 0, 2]),
    "churn": list([1, 0, 1, 0, 1, 0, 0, 0, 1, 0])
}
df = pd.DataFrame(data)

X = df[["tenure_months", "monthly_charges", "contract_type"]]
y = df["churn"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

st.title("Telecom Customer Churn Prediction")
tenure = st.slider("Tenure (Months)", 1, 72, 12)
charges = st.number_input("Monthly Charges ($)", 20.0, 120.0, 70.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}

if st.button("Predict Churn Risk"):
    pred = model.predict([[tenure, charges, contract_map[contract]]])[0]
    prob = model.predict_proba([[tenure, charges, contract_map[contract]]])[0][1]
    if pred == 1:
        st.error(f"High Churn Risk! Probability: {prob:.0%}")
    else:
        st.success(f"Low Churn Risk (Customer Likely to Stay). Risk: {prob:.0%}")
