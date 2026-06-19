"""Streamlit front-end for Heart Attack Prediction."""

import json
from typing import Any, Dict

import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/predict"
METRICS_URL = "http://127.0.0.1:8000/metrics"
DEFAULTS = {
    "Sex": "M",
    "ChestPainType": "ATA",
    "RestingECG": "Normal",
    "ExerciseAngina": "N",
    "ST_Slope": "Up",
    "Age": 54,
    "RestingBP": 130,
    "Cholesterol": 240,
    "FastingBS": 0,
    "MaxHR": 150,
    "Oldpeak": 1.0,
}
FIELD_DESCRIPTIONS = {
    "Sex": "Biological sex of the patient (M/F).",
    "Chest Pain Type": "Chest pain category: TA=Typical Angina, ATA=Atypical Angina, NAP=Non-Anginal Pain, ASY=Asymptomatic.",
    "Resting ECG": "Resting electrocardiogram results: Normal, ST (ST-T abnormality), LVH (left ventricular hypertrophy).",
    "Exercise Angina": "Whether exercise induces angina (Y=yes, N=no).",
    "ST Slope": "Slope of the ST segment during peak exercise (Up, Flat, Down).",
    "Age": "Age of the patient in years.",
    "Resting BP": "Resting blood pressure (mm Hg).",
    "Cholesterol": "Serum cholesterol level (mg/dl).",
    "Fasting BS": "Fasting blood sugar > 120 mg/dl (1=true, 0=false).",
    "MaxHR": "Maximum heart rate achieved during exercise.",
    "Oldpeak": "ST depression induced by exercise relative to rest.",
}


st.set_page_config(page_title="Heart Attack Predictor", page_icon="❤️", layout="centered")
st.title("Heart Attack Risk Prediction")
st.write(
    "Enter patient details and click **Predict Risk**. "
    "Values are prefilled with a demo example; adjust them as needed."
)

with st.expander("Field descriptions"):
    for name, desc in FIELD_DESCRIPTIONS.items():
        st.markdown(f"- **{name}**: {desc}")


@st.cache_data(show_spinner=False)
def fetch_metrics():
    try:
        response = requests.get(METRICS_URL, timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def predict(payload: Dict[str, Any]):
    try:
        response = requests.post(API_URL, json=payload, timeout=10)
        response.raise_for_status()
    except requests.RequestException as err:
        st.error(f"Failed to contact API at {API_URL}: {err}")
        return None

    try:
        return response.json()
    except json.JSONDecodeError:
        st.error("API returned non-JSON response.")
        return None


with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        Sex = st.selectbox("Sex", ["M", "F"], index=0 if DEFAULTS["Sex"] == "M" else 1)
        ChestPainType = st.selectbox(
            "Chest Pain Type", ["TA", "ATA", "NAP", "ASY"], index=["TA", "ATA", "NAP", "ASY"].index(DEFAULTS["ChestPainType"])
        )
        RestingECG = st.selectbox(
            "Resting ECG", ["Normal", "ST", "LVH"], index=["Normal", "ST", "LVH"].index(DEFAULTS["RestingECG"])
        )
        ExerciseAngina = st.selectbox(
            "Exercise Angina (Y/N)",
            ["Y", "N"],
            index=["Y", "N"].index(DEFAULTS["ExerciseAngina"]),
        )
        ST_Slope = st.selectbox(
            "ST Slope", ["Up", "Flat", "Down"], index=["Up", "Flat", "Down"].index(DEFAULTS["ST_Slope"])
        )
        Age = st.number_input("Age", min_value=0, max_value=120, value=DEFAULTS["Age"])
    with col2:
        RestingBP = st.number_input("Resting BP", min_value=0, max_value=300, value=DEFAULTS["RestingBP"])
        Cholesterol = st.number_input("Cholesterol", min_value=0, max_value=1000, value=DEFAULTS["Cholesterol"])
        FastingBS = st.selectbox("Fasting BS (0/1)", [0, 1], index=DEFAULTS["FastingBS"])
        MaxHR = st.number_input("Max Heart Rate (MaxHR)", min_value=0, max_value=250, value=DEFAULTS["MaxHR"])
        Oldpeak = st.number_input("Oldpeak", min_value=-5.0, max_value=10.0, value=float(DEFAULTS["Oldpeak"]), step=0.1)

    submitted = st.form_submit_button("Predict Risk", use_container_width=True)

metrics = fetch_metrics()
if metrics and metrics.get("train_accuracy") is not None:
    st.info(f"Model training accuracy: **{metrics['train_accuracy'] * 100:.2f}%**")

if submitted:
    payload = {
        "Sex": Sex,
        "ChestPainType": ChestPainType,
        "RestingECG": RestingECG,
        "ExerciseAngina": ExerciseAngina,
        "ST_Slope": ST_Slope,
        "Age": Age,
        "RestingBP": RestingBP,
        "Cholesterol": Cholesterol,
        "FastingBS": FastingBS,
        "MaxHR": MaxHR,
        "Oldpeak": Oldpeak,
    }

    with st.spinner("Contacting model API..."):
        result = predict(payload)

    if result is not None:
        probability = result["probability"] * 100
        if probability < 20:
            alert = st.success
            risk_label = "Low Risk"
        elif probability < 50:
            alert = st.warning
            risk_label = "Moderate Risk"
        else:
            alert = st.error
            risk_label = "High Risk"

        alert(
            f"**{risk_label}** — Probability of heart disease: **{probability:.2f}%**"
        )
        accuracy = (
            result.get("train_accuracy")
            or result.get("accuracy")
            or (metrics.get("train_accuracy") if metrics else None)
        )
        if accuracy is not None:
            st.info(f"Model training accuracy: **{accuracy * 100:.2f}%**")
        st.json(result)

