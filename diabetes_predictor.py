"""
Diabetes Early Detection & Treatment Recommendation System
===========================================================
Two-stage pipeline using the Pima Indians Diabetes Dataset:
  Stage 1 — ML-based early detection (binary classification)
  Stage 2 — Rule-based treatment recommendation (clinical guidelines)

Install:  pip install -r requirements.txt
Run:      python diabetes_predictor.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
from pathlib import Path

from sklearn.datasets import fetch_openml
from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold, cross_val_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, roc_auc_score, roc_curve, RocCurveDisplay,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
np.random.seed(42)

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────
# 1.  DATA LOADING & CLEANING
# ──────────────────────────────────────────────

def load_data():
    """
    Load the Pima Indians Diabetes dataset from OpenML.
    Falls back to a local CSV if already downloaded.
    """
    local_path = Path("pima_diabetes.csv")
    if local_path.exists():
        df = pd.read_csv(local_path)
        print(f"  Loaded local dataset → {local_path} ({len(df)} rows)")
        return df

    print("  Fetching Pima Indians Diabetes dataset from OpenML …")
    data = fetch_openml(data_id=37, as_frame=True, parser="auto")
    df = data.frame
    # Standardise column names
    df.columns = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome",
    ]
    # Convert all feature columns to numeric (OpenML may return categoricals)
    for col in df.columns:
        if col != df.columns[-1]:  # skip target for now
            df[col] = pd.to_numeric(df[col].astype(str), errors="coerce")

    # Outcome arrives as categorical ('tested_positive'/'tested_negative')
    df["Outcome"] = df["Outcome"].astype(str)
    if df["Outcome"].iloc[0] in ("tested_positive", "tested_negative"):
        df["Outcome"] = (df["Outcome"] == "tested_positive").astype(int)
    else:
        df["Outcome"] = df["Outcome"].astype(float).astype(int)

    df.to_csv(local_path, index=False)
    print(f"  Saved → {local_path} ({len(df)} rows)")
    return df


def clean_data(df):
    """
    In the Pima dataset, 0 values in Glucose, BloodPressure, SkinThickness,
    Insulin, and BMI are physiologically impossible — treat them as missing
    and impute with the column median.
    """
    df = df.copy()
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[zero_cols] = df[zero_cols].replace(0, np.nan)

    missing_before = df[zero_cols].isnull().sum()
    print("\n  Missing (disguised zeros) per column:")
    for col, cnt in missing_before.items():
        if cnt > 0:
            print(f"    {col:>28}: {cnt}")

    imputer = SimpleImputer(strategy="median")
    df[zero_cols] = imputer.fit_transform(df[zero_cols])
    print("  → Imputed with median values.")
    return df


# ──────────────────────────────────────────────
# 2.  FEATURE ENGINEERING
# ──────────────────────────────────────────────

def engineer_features(df):
    """Add interaction and derived features that help tree and linear models."""
    df = df.copy()
    df["Glucose_BMI"] = df["Glucose"] * df["BMI"]
    df["Age_Pregnancies"] = df["Age"] * df["Pregnancies"]
    df["Insulin_Glucose"] = df["Insulin"] / (df["Glucose"] + 1e-6)
    df["BP_BMI"] = df["BloodPressure"] * df["BMI"]

    # Age bins (ordinal)
    df["AgeBin"] = pd.cut(
        df["Age"].clip(1, 99), bins=[0, 30, 45, 60, 100], labels=[0, 1, 2, 3]
    ).fillna(0).astype(int)

    # BMI category (ordinal)
    df["BMICat"] = pd.cut(
        df["BMI"].clip(1, 59), bins=[0, 18.5, 25, 30, 60], labels=[0, 1, 2, 3]
    ).fillna(1).astype(int)

    print(f"  Engineered features → {df.shape[1]} total columns")
    return df


# ──────────────────────────────────────────────
# 3.  PREPROCESSING & SPLIT
# ──────────────────────────────────────────────

def prepare_data(df):
    """Split into X/y, scale features, return train/test sets."""
    feature_cols = [c for c in df.columns if c != "Outcome"]
    X = df[feature_cols].values
    y = df["Outcome"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"  Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")
    print(f"  Class balance (train): {np.bincount(y_train)} "
          f"({np.mean(y_train)*100:.1f}% positive)")
    return X_train, X_test, y_train, y_test, scaler, feature_cols


# ──────────────────────────────────────────────
# 4.  MODEL TRAINING & HYPERPARAMETER TUNING
# ──────────────────────────────────────────────

def get_models_and_params():
    """Define models and their hyperparameter grids."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=2000, random_state=42),
            "params": {
                "C": [0.01, 0.1, 1, 10],
                "penalty": ["l2"],
                "class_weight": [None, "balanced"],
            },
        },
        "SVM": {
            "model": SVC(random_state=42, probability=True),
            "params": {
                "C": [0.1, 1, 10],
                "kernel": ["rbf", "linear"],
                "gamma": ["scale", "auto"],
                "class_weight": [None, "balanced"],
            },
        },
        "Random Forest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                "n_estimators": [100, 200, 300],
                "max_depth": [5, 8, 12, None],
                "min_samples_split": [2, 5],
                "class_weight": [None, "balanced"],
            },
        },
        "XGBoost": {
            "model": XGBClassifier(
                eval_metric="logloss", random_state=42, verbosity=0,
            ),
            "params": {
                "n_estimators": [100, 200, 300],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.05, 0.1],
                "subsample": [0.8, 1.0],
                "scale_pos_weight": [1, 1.8],
            },
        },
        "KNN": {
            "model": KNeighborsClassifier(),
            "params": {
                "n_neighbors": [3, 5, 7, 11],
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan"],
            },
        },
    }
    return models, cv


def train_all_models(X_train, y_train, X_test, y_test):
    """Grid-search each model, return results dict sorted by F1."""
    models, cv = get_models_and_params()
    results = {}

    print()
    for name, cfg in models.items():
        print(f"  Tuning {name} …", end="", flush=True)
        gs = GridSearchCV(
            cfg["model"], cfg["params"],
            cv=cv, scoring="f1", n_jobs=-1, refit=True,
        )
        gs.fit(X_train, y_train)

        best = gs.best_estimator_
        y_pred = best.predict(X_test)
        y_proba = best.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        results[name] = {
            "model": best,
            "accuracy": acc,
            "f1": f1,
            "auc": auc,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "best_params": gs.best_params_,
        }
        print(f"  Acc={acc:.3f}  F1={f1:.3f}  AUC={auc:.3f}")

    return dict(sorted(results.items(), key=lambda x: -x[1]["f1"]))


def print_evaluation(results, y_test):
    """Print a summary table and detailed classification reports."""
    print("\n" + "=" * 65)
    print("  MODEL COMPARISON — DIABETES EARLY DETECTION")
    print("=" * 65)
    print(f"  {'Model':<22} {'Accuracy':>9} {'F1':>9} {'AUC-ROC':>9}")
    print("  " + "─" * 52)
    for name, res in results.items():
        print(f"  {name:<22} {res['accuracy']:>9.3f} {res['f1']:>9.3f} {res['auc']:>9.3f}")

    # Best model details
    best_name = next(iter(results))
    best_res = results[best_name]
    print(f"\n  ✓ Best model: {best_name}  (F1={best_res['f1']:.3f})")
    print(f"    Best params: {best_res['best_params']}")
    print(f"\n  Classification Report ({best_name}):")
    print(classification_report(
        y_test, best_res["y_pred"],
        target_names=["No Diabetes", "Diabetes"],
    ))
    return best_name, best_res


# ──────────────────────────────────────────────
# 5.  VISUALISATIONS
# ──────────────────────────────────────────────

def plot_all(results, y_test, feature_cols):
    """Generate confusion matrix, ROC curves, and feature importance plots."""

    # --- Confusion matrix for best model ---
    best_name = next(iter(results))
    best_res = results[best_name]

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    fig.suptitle("Diabetes Early Detection — Model Results",
                 fontsize=14, fontweight="bold")

    # 1. Confusion matrix
    ax = axes[0]
    cm = confusion_matrix(y_test, best_res["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Diabetes", "Diabetes"],
                yticklabels=["No Diabetes", "Diabetes"], ax=ax)
    ax.set_title(f"Confusion Matrix — {best_name}")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")

    # 2. ROC curves for all models
    ax2 = axes[1]
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        ax2.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})")
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax2.set_title("ROC Curves — All Models")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(fontsize=8)

    # 3. Feature importance (best model if tree-based, else first tree model)
    ax3 = axes[2]
    imp_model = None
    imp_name = ""
    for n, r in results.items():
        if hasattr(r["model"], "feature_importances_"):
            imp_model = r["model"]
            imp_name = n
            break
    if imp_model is not None:
        imp = pd.Series(imp_model.feature_importances_, index=feature_cols)
        imp.sort_values().tail(10).plot(kind="barh", ax=ax3, color="#4C72B0")
        ax3.set_title(f"Top 10 Features — {imp_name}")
        ax3.set_xlabel("Importance")
    else:
        ax3.text(0.5, 0.5, "No tree-based model", ha="center", va="center")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "detection_results.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n  Plot saved → {out_path}")
    plt.close()

    # --- Accuracy comparison bar chart ---
    fig2, ax4 = plt.subplots(figsize=(8, 4))
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    f1s = [results[n]["f1"] for n in names]
    x = np.arange(len(names))
    w = 0.35
    ax4.bar(x - w/2, accs, w, label="Accuracy", color="#4C72B0")
    ax4.bar(x + w/2, f1s, w, label="F1 Score", color="#DD8452")
    ax4.set_xticks(x)
    ax4.set_xticklabels(names, rotation=15, ha="right")
    ax4.set_ylim(0.5, 1.0)
    ax4.set_title("Model Comparison")
    ax4.legend()
    plt.tight_layout()
    out_path2 = OUTPUT_DIR / "model_comparison.png"
    plt.savefig(out_path2, dpi=150, bbox_inches="tight")
    print(f"  Plot saved → {out_path2}")
    plt.close()


# ──────────────────────────────────────────────
# 6.  TREATMENT RECOMMENDATION (Rule-Based)
# ──────────────────────────────────────────────

def recommend_treatment(patient_features, feature_cols):
    """
    Rule-based treatment recommendation following general clinical guidelines.
    Takes raw (unscaled) patient feature values.
    """
    p = dict(zip(feature_cols, patient_features))

    # --- Medication ---
    glucose = p.get("Glucose", 100)
    bmi = p.get("BMI", 25)
    age = p.get("Age", 40)
    bp = p.get("BloodPressure", 80)

    if glucose >= 200 or (glucose >= 160 and bmi >= 30):
        medication = "Insulin therapy — consult endocrinologist immediately"
        med_urgency = "HIGH"
    elif glucose >= 140 or bmi >= 30:
        medication = "Metformin (first-line oral medication)"
        med_urgency = "MODERATE"
    elif glucose >= 126:
        medication = "Metformin — low dose, monitor HbA1c in 3 months"
        med_urgency = "LOW"
    else:
        medication = "No medication yet — lifestyle changes first"
        med_urgency = "MINIMAL"

    # --- Diet plan ---
    if bmi >= 30:
        diet = "Low-carb / ketogenic diet (< 50g carbs/day), calorie deficit"
    elif bmi >= 25:
        diet = "Mediterranean diet — whole grains, lean protein, healthy fats"
    else:
        diet = "Balanced diet — maintain portions, limit refined sugar"

    # --- Exercise plan ---
    if age >= 65 or bp >= 100:
        exercise = "Light walking 30 min/day, gentle yoga, swimming"
    elif bmi >= 35:
        exercise = "Low-impact cardio (walking, cycling) 30 min × 5 days/week"
    elif bmi >= 25:
        exercise = "Moderate cardio + strength training 45 min × 5 days/week"
    else:
        exercise = "Strength training + HIIT 45 min × 4-5 days/week"

    # --- Monitoring ---
    if glucose >= 200:
        monitoring = "Weekly fasting glucose + HbA1c every 3 months"
    elif glucose >= 140:
        monitoring = "Bi-weekly fasting glucose + HbA1c every 3 months"
    else:
        monitoring = "Monthly fasting glucose + annual HbA1c"

    return {
        "medication": medication,
        "med_urgency": med_urgency,
        "diet": diet,
        "exercise": exercise,
        "monitoring": monitoring,
    }


# ──────────────────────────────────────────────
# 7.  SINGLE-PATIENT PREDICTION
# ──────────────────────────────────────────────

def predict_and_recommend(patient_dict, best_model, scaler, feature_cols, df_raw):
    """
    Full pipeline for a new patient:
      1. Predict diabetes risk
      2. If positive → recommend treatment
    """
    # Build feature vector in correct order
    raw_values = [patient_dict[c] for c in feature_cols]
    X_raw = pd.DataFrame([patient_dict], columns=feature_cols)

    # Engineer features (same as training)
    X_raw["Glucose_BMI"] = X_raw["Glucose"] * X_raw["BMI"]
    X_raw["Age_Pregnancies"] = X_raw["Age"] * X_raw["Pregnancies"]
    X_raw["Insulin_Glucose"] = X_raw["Insulin"] / (X_raw["Glucose"] + 1e-6)
    X_raw["BP_BMI"] = X_raw["BloodPressure"] * X_raw["BMI"]
    X_raw["AgeBin"] = pd.cut(
        X_raw["Age"], bins=[0, 30, 45, 60, 100], labels=[0, 1, 2, 3]
    ).astype(int)
    X_raw["BMICat"] = pd.cut(
        X_raw["BMI"], bins=[0, 18.5, 25, 30, 60], labels=[0, 1, 2, 3]
    ).astype(int)

    # Ensure column order matches training
    all_feature_cols = [c for c in df_raw.columns if c != "Outcome"]
    X_raw = X_raw[all_feature_cols]

    X_scaled = scaler.transform(X_raw.values)
    proba = best_model.predict_proba(X_scaled)[0]
    pred = best_model.predict(X_scaled)[0]

    risk_pct = proba[1] * 100

    print("\n" + "━" * 58)
    print("  DIABETES EARLY DETECTION — PATIENT REPORT")
    print("━" * 58)
    print(f"  Patient data:")
    for k, v in patient_dict.items():
        print(f"    {k:>30}: {v}")
    print()

    if pred == 1:
        print(f"  ⚠  RESULT: DIABETES DETECTED  (risk score: {risk_pct:.1f}%)")
    else:
        print(f"  ✓  RESULT: NO DIABETES DETECTED  (risk score: {risk_pct:.1f}%)")

    if pred == 1 or risk_pct >= 40:
        print("\n  ── TREATMENT RECOMMENDATIONS ──")
        recs = recommend_treatment(raw_values, list(patient_dict.keys()))
        print(f"    Urgency     : {recs['med_urgency']}")
        print(f"    Medication  : {recs['medication']}")
        print(f"    Diet        : {recs['diet']}")
        print(f"    Exercise    : {recs['exercise']}")
        print(f"    Monitoring  : {recs['monitoring']}")
    else:
        print("\n  ── PREVENTIVE ADVICE ──")
        print("    Maintain healthy weight, exercise regularly,")
        print("    limit sugar intake, annual screening recommended.")

    print("━" * 58)


# ──────────────────────────────────────────────
# 8.  MAIN
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 58)
    print("  DIABETES EARLY DETECTION & TREATMENT SYSTEM")
    print("=" * 58)

    # --- Load & clean ---
    print("\n[1/6] Loading data …")
    df = load_data()

    print("\n[2/6] Cleaning data …")
    df = clean_data(df)

    # --- Feature engineering ---
    print("\n[3/6] Engineering features …")
    df = engineer_features(df)

    # --- Prepare ---
    print("\n[4/6] Preparing train/test split …")
    X_train, X_test, y_train, y_test, scaler, feature_cols = prepare_data(df)

    # --- Train ---
    print("\n[5/6] Training & tuning models …")
    results = train_all_models(X_train, y_train, X_test, y_test)
    best_name, best_res = print_evaluation(results, y_test)

    # Save best model
    model_path = OUTPUT_DIR / "best_diabetes_model.joblib"
    joblib.dump({
        "model": best_res["model"],
        "scaler": scaler,
        "feature_cols": feature_cols,
        "model_name": best_name,
    }, model_path)
    print(f"\n  Model saved → {model_path}")

    # --- Plots ---
    print("\n[6/6] Generating visualisations …")
    plot_all(results, y_test, feature_cols)

    # --- Demo: predict for a new patient ---
    # These are the 8 original Pima features (before engineering)
    original_features = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
    ]
    sample_patient = {
        "Pregnancies": 3,
        "Glucose": 170,
        "BloodPressure": 85,
        "SkinThickness": 30,
        "Insulin": 150,
        "BMI": 33.2,
        "DiabetesPedigreeFunction": 0.672,
        "Age": 45,
    }
    predict_and_recommend(sample_patient, best_res["model"], scaler, original_features, df)

    # Second patient — likely healthy
    healthy_patient = {
        "Pregnancies": 1,
        "Glucose": 95,
        "BloodPressure": 72,
        "SkinThickness": 20,
        "Insulin": 80,
        "BMI": 23.1,
        "DiabetesPedigreeFunction": 0.250,
        "Age": 28,
    }
    predict_and_recommend(healthy_patient, best_res["model"], scaler, original_features, df)

    print("\n  Done. All outputs saved to ./output/")
