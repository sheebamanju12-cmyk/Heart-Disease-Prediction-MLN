
import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load Model and Scaler
model = joblib.load("heart_disease_model.pkl")
scaler = joblib.load("heart_disease_scaler.pkl")

# Website Title
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Disease Prediction System")
st.write("Machine Learning Based Prediction using Logistic Regression")

st.info("Enter all 13 patient parameters below for an educational prediction.")

# Patient Details
st.subheader("Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 1, 120, 45)

    sex = st.selectbox(
        "Sex", [0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male"
    )

    cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])

    trestbps = st.number_input(
        "Resting Blood Pressure (mm Hg)", 50, 250, 120
    )

    chol = st.number_input(
        "Cholesterol (mg/dl)", 50, 700, 200
    )

    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    restecg = st.selectbox("Resting ECG", [0, 1, 2])

with col2:
    thalach = st.number_input(
        "Maximum Heart Rate", 40, 250, 150
    )

    exang = st.selectbox(
        "Exercise Induced Angina",
        [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    oldpeak = st.number_input(
        "Oldpeak", 0.0, 10.0, 1.0, step=0.1
    )

    slope = st.selectbox("Slope", [0, 1, 2])

    ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])

    thal = st.selectbox("Thal", [0, 1, 2, 3])

# Prediction Button
if st.button("Predict Heart Disease"):

    input_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol,
        fbs, restecg, thalach, exang,
        oldpeak, slope, ca, thal
    ]], columns=[
        'age', 'sex', 'cp', 'trestbps', 'chol',
        'fbs', 'restecg', 'thalach', 'exang',
        'oldpeak', 'slope', 'ca', 'thal'
    ])

    # Feature Scaling
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.warning(
            "Model Prediction: Heart Disease Indicated"
        )
    else:
        st.success(
            "Model Prediction: No Heart Disease Indicated"
        )

    st.caption(
        "Educational demonstration only. "
        "This result is not a medical diagnosis. "
        "Consult a qualified healthcare professional."
    )
