"""
Streamlit Frontend — Diabetes Early Detection & Treatment Recommendations
Run:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

MODEL_PATH = Path("output/best_diabetes_model.joblib")


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def engineer_single(row: dict) -> pd.DataFrame:
    """Replicate the same feature engineering used during training."""
    df = pd.DataFrame([row])
    df["Glucose_BMI"] = df["Glucose"] * df["BMI"]
    df["Age_Pregnancies"] = df["Age"] * df["Pregnancies"]
    df["Insulin_Glucose"] = df["Insulin"] / (df["Glucose"] + 1e-6)
    df["BP_BMI"] = df["BloodPressure"] * df["BMI"]
    df["AgeBin"] = pd.cut(
        df["Age"].clip(1, 99), bins=[0, 30, 45, 60, 100], labels=[0, 1, 2, 3]
    ).fillna(0).astype(int)
    df["BMICat"] = pd.cut(
        df["BMI"].clip(1, 59), bins=[0, 18.5, 25, 30, 60], labels=[0, 1, 2, 3]
    ).fillna(1).astype(int)
    return df


def get_treatment(patient: dict):
    """Rule-based treatment recommendation."""
    glucose = patient["Glucose"]
    bmi = patient["BMI"]
    age = patient["Age"]
    bp = patient["BloodPressure"]

    # Medication
    if glucose >= 200 or (glucose >= 160 and bmi >= 30):
        medication = "Insulin therapy — consult endocrinologist immediately"
        urgency = "🔴 HIGH"
    elif glucose >= 140 or bmi >= 30:
        medication = "Metformin (first-line oral medication)"
        urgency = "🟠 MODERATE"
    elif glucose >= 126:
        medication = "Metformin — low dose, monitor HbA1c in 3 months"
        urgency = "🟡 LOW"
    else:
        medication = "No medication yet — lifestyle changes first"
        urgency = "🟢 MINIMAL"

    # Diet
    if bmi >= 30:
        diet = "Low-carb / ketogenic diet (< 50g carbs/day), calorie deficit"
    elif bmi >= 25:
        diet = "Mediterranean diet — whole grains, lean protein, healthy fats"
    else:
        diet = "Balanced diet — maintain portions, limit refined sugar"

    # Exercise
    if age >= 65 or bp >= 100:
        exercise = "Light walking 30 min/day, gentle yoga, swimming"
    elif bmi >= 35:
        exercise = "Low-impact cardio (walking, cycling) 30 min × 5 days/week"
    elif bmi >= 25:
        exercise = "Moderate cardio + strength training 45 min × 5 days/week"
    else:
        exercise = "Strength training + HIIT 45 min × 4-5 days/week"

    # Monitoring
    if glucose >= 200:
        monitoring = "Weekly fasting glucose + HbA1c every 3 months"
    elif glucose >= 140:
        monitoring = "Bi-weekly fasting glucose + HbA1c every 3 months"
    else:
        monitoring = "Monthly fasting glucose + annual HbA1c"

    return {
        "Urgency": urgency,
        "Medication": medication,
        "Diet Plan": diet,
        "Exercise Plan": exercise,
        "Monitoring": monitoring,
    }


# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="Diabetes Early Detection",
    page_icon="🩺",
    layout="centered",
)

st.title("🩺 Diabetes Early Detection & Treatment")
st.caption("Powered by ML — trained on the Pima Indians Diabetes Dataset")

bundle = load_model()
if bundle is None:
    st.error(
        "**Model not found.** Run `python diabetes_predictor.py` first to train and save the model."
    )
    st.stop()

model = bundle["model"]
scaler = bundle["scaler"]
feature_cols = bundle["feature_cols"]
model_name = bundle["model_name"]

st.markdown(f"**Active model:** {model_name}")

# ──────────────────────────────────────────────
# Sidebar — Model quality metrics
# ──────────────────────────────────────────────

with st.sidebar:
    st.header("📊 Model Quality")
    st.markdown("""
    These metrics tell you **how reliable** the prediction is:

    | Metric | Value | Meaning |
    |--------|-------|---------|
    | **Accuracy** | 76.0% | Overall correct predictions |
    | **F1 Score** | 0.694 | Balance of precision & recall |
    | **AUC-ROC** | 0.831 | Separation quality (1.0 = perfect) |

    > **AUC-ROC of 0.83** means the model correctly ranks a random diabetic patient higher than a random non-diabetic patient **83% of the time**.

    ---
    **What the inputs mean:**
    - **Pregnancies** — total number of pregnancies
    - **Glucose** — fasting plasma glucose (mg/dL) from oral glucose tolerance test
    - **Blood Pressure** — diastolic blood pressure (mmHg)
    - **Skin Thickness** — triceps skinfold thickness (mm)
    - **Insulin** — 2-hour serum insulin (μU/mL)
    - **BMI** — body mass index (weight in kg / height in m²)
    - **Diabetes Pedigree** — genetic risk score based on family history (0.08–2.5)
    - **Age** — age in years
    """)

    # Show plots if they exist
    results_img = Path("output/detection_results.png")
    comparison_img = Path("output/model_comparison.png")
    if results_img.exists():
        st.image(str(results_img), caption="Detection Results", use_column_width=True)
    if comparison_img.exists():
        st.image(str(comparison_img), caption="Model Comparison", use_column_width=True)


# ──────────────────────────────────────────────
# Input form
# ──────────────────────────────────────────────

st.subheader("Enter Patient Data")
st.markdown("Fill in the clinical values below and click **Predict**.")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
    glucose = st.number_input("Glucose (mg/dL)", min_value=40, max_value=300, value=120, step=1)
    blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=20, max_value=150, value=80, step=1)
    skin_thickness = st.number_input("Skin Thickness (mm)", min_value=5, max_value=100, value=25, step=1)

with col2:
    insulin = st.number_input("Insulin (μU/mL)", min_value=10, max_value=900, value=80, step=5)
    bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=60.0, value=25.0, step=0.1, format="%.1f")
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.05, max_value=2.50, value=0.35, step=0.01, format="%.3f")
    age = st.number_input("Age (years)", min_value=18, max_value=100, value=30, step=1)


# ──────────────────────────────────────────────
# Prediction
# ──────────────────────────────────────────────

if st.button("🔍 Predict", type="primary"):
    patient = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }

    # Engineer features & scale
    X_new = engineer_single(patient)
    X_new = X_new[feature_cols]
    X_scaled = scaler.transform(X_new.values)

    # Predict
    pred = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]
    risk_pct = proba[1] * 100

    st.divider()

    # Result
    if pred == 1:
        st.error(f"⚠️ **DIABETES DETECTED** — Risk Score: **{risk_pct:.1f}%**")
    else:
        if risk_pct >= 40:
            st.warning(f"⚡ **BORDERLINE** — Risk Score: **{risk_pct:.1f}%** (monitor closely)")
        else:
            st.success(f"✅ **NO DIABETES DETECTED** — Risk Score: **{risk_pct:.1f}%**")

    # Risk gauge
    st.markdown("##### Risk Score")
    st.progress(min(risk_pct / 100, 1.0))
    st.caption(f"{risk_pct:.1f}% probability of diabetes")

    # Treatment / advice
    if pred == 1 or risk_pct >= 40:
        st.markdown("### 💊 Treatment Recommendations")
        recs = get_treatment(patient)
        for label, value in recs.items():
            st.markdown(f"**{label}:** {value}")
    else:
        st.markdown("### 🌿 Preventive Advice")
        st.markdown("""
        - Maintain a healthy weight and active lifestyle
        - Limit refined sugar and processed carbs
        - Annual blood glucose screening recommended
        - Stay hydrated, manage stress, get 7-8 hours of sleep
        """)

    # Show raw input summary
    with st.expander("📋 Input Summary"):
        st.dataframe(pd.DataFrame([patient]).T.rename(columns={0: "Value"}))

    st.caption("⚕️ *This is a screening tool, not a medical diagnosis. Always consult a healthcare professional.*")
