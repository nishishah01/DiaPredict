"""
Personalized Diabetes Treatment Recommendation System
======================================================
Mini ML Project — generates synthetic patient data, trains
classification models, and recommends personalized treatments.

Install deps:  pip install pandas numpy scikit-learn xgboost matplotlib seaborn
Run:           python diabetes_treatment_ml.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score)
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

#data generation
def generate_dataset(n=1000):
    """
    Generate realistic synthetic patient records.
    Treatment labels are rule-based so the model has a real signal to learn.
    """
    age        = np.random.randint(25, 80, n)
    bmi        = np.round(np.random.normal(28, 6, n).clip(16, 50), 1)
    hba1c      = np.round(np.random.normal(7.5, 1.8, n).clip(4.5, 14), 1)
    glucose    = np.random.randint(70, 300, n)           # fasting mg/dL
    blood_pressure = np.random.randint(60, 140, n)       # diastolic mmHg
    cholesterol = np.random.randint(120, 320, n)         # total mg/dL
    insulin    = np.round(np.random.normal(15, 8, n).clip(2, 60), 1)
    diabetes_duration = np.random.randint(0, 25, n)      # years since diagnosis

    activity_level = np.random.choice(
        ["sedentary", "light", "moderate", "active"], n,
        p=[0.35, 0.30, 0.25, 0.10]
    )
    smoking = np.random.choice(["yes", "no"], n, p=[0.25, 0.75])
    diet_quality = np.random.choice(["poor", "average", "good"], n,
                                     p=[0.30, 0.45, 0.25])
    family_history = np.random.choice(["yes", "no"], n, p=[0.40, 0.60])

    df = pd.DataFrame({
        "age": age,
        "bmi": bmi,
        "hba1c": hba1c,
        "glucose": glucose,
        "blood_pressure": blood_pressure,
        "cholesterol": cholesterol,
        "insulin": insulin,
        "diabetes_duration": diabetes_duration,
        "activity_level": activity_level,
        "smoking": smoking,
        "diet_quality": diet_quality,
        "family_history": family_history,
    })

    # ── Rule-based labels (simulate clinical guidelines) ──────────────────
    def assign_medication(row):
        if row.hba1c >= 9 or row.glucose >= 250:
            return "insulin"
        elif row.hba1c >= 7 or row.glucose >= 140:
            return "metformin"
        else:
            return "lifestyle_only"

    def assign_diet(row):
        if row.bmi >= 30 or row.cholesterol >= 240:
            return "low_carb"
        elif row.diet_quality == "poor" or row.hba1c >= 7.5:
            return "mediterranean"
        else:
            return "balanced"

    def assign_exercise(row):
        if row.activity_level == "sedentary" or row.bmi >= 35:
            return "light_walking"
        elif row.blood_pressure >= 100 or row.age >= 65:
            return "moderate_cardio"
        else:
            return "strength_and_cardio"

    df["medication"]  = df.apply(assign_medication, axis=1)
    df["diet_plan"]   = df.apply(assign_diet, axis=1)
    df["exercise_plan"] = df.apply(assign_exercise, axis=1)

    # Add mild noise so the model isn't trivially perfect
    noise_idx = np.random.choice(df.index, size=int(0.06 * n), replace=False)
    meds  = ["insulin", "metformin", "lifestyle_only"]
    diets = ["low_carb", "mediterranean", "balanced"]
    exs   = ["light_walking", "moderate_cardio", "strength_and_cardio"]
    df.loc[noise_idx, "medication"]   = np.random.choice(meds, len(noise_idx))
    df.loc[noise_idx, "diet_plan"]    = np.random.choice(diets, len(noise_idx))
    df.loc[noise_idx, "exercise_plan"] = np.random.choice(exs, len(noise_idx))

    return df

#preprocessing
def preprocess(df):
    df = df.copy()

    # Encode categoricals
    cat_cols = ["activity_level", "smoking", "diet_quality", "family_history"]
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])

    feature_cols = [
        "age", "bmi", "hba1c", "glucose", "blood_pressure",
        "cholesterol", "insulin", "diabetes_duration",
        "activity_level", "smoking", "diet_quality", "family_history"
    ]
    target_cols = ["medication", "diet_plan", "exercise_plan"]

    X = df[feature_cols]
    y = {t: LabelEncoder().fit_transform(df[t]) for t in target_cols}
    label_maps = {t: dict(enumerate(sorted(df[t].unique()))) for t in target_cols}

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)

    return X_scaled, y, label_maps, feature_cols

#model training and evaluation

def train_and_evaluate(X, y_all, label_maps, feature_cols):
    results = {}

    for target, y in y_all.items():
        print(f"\n{'='*55}")
        print(f"  Target: {target.upper()}")
        print(f"{'='*55}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        models = {
            "Random Forest": RandomForestClassifier(
                n_estimators=150, max_depth=8, random_state=42
            ),
            "XGBoost": XGBClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.1,
                use_label_encoder=False, eval_metric="mlogloss",
                random_state=42, verbosity=0
            ),
        }

        best_model, best_acc, best_name = None, 0, ""
        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            acc   = accuracy_score(y_test, preds)
            print(f"\n  [{name}]  Accuracy: {acc:.3f}")
            print(classification_report(
                y_test, preds,
                target_names=list(label_maps[target].values()),
                zero_division=0
            ))
            if acc > best_acc:
                best_acc, best_model, best_name = acc, model, name

        print(f"  ✓ Best model for '{target}': {best_name} ({best_acc:.3f})")
        results[target] = {
            "model": best_model,
            "name":  best_name,
            "acc":   best_acc,
            "X_test": X_test,
            "y_test": y_test,
            "label_map": label_maps[target],
            "feature_cols": feature_cols,
        }

    return results


# ──────────────────────────────────────────────
# 4.  VISUALISATIONS
# ──────────────────────────────────────────────

def plot_results(results, df):
    n_targets = len(results)
    fig, axes = plt.subplots(2, n_targets, figsize=(6 * n_targets, 10))
    fig.suptitle("Diabetes Treatment Recommendation — Model Results",
                 fontsize=14, fontweight="bold")

    for col, (target, res) in enumerate(results.items()):
        model    = res["model"]
        X_test   = res["X_test"]
        y_test   = res["y_test"]
        labels   = list(res["label_map"].values())
        feat_cols = res["feature_cols"]

        # Confusion matrix
        ax = axes[0][col]
        cm = confusion_matrix(y_test, model.predict(X_test))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_title(f"{target}\n({res['name']}, acc={res['acc']:.2f})",
                     fontsize=10)
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
        ax.tick_params(axis='x', rotation=30)

        # Feature importance
        ax2 = axes[1][col]
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=feat_cols)
            imp.sort_values().tail(8).plot(kind="barh", ax=ax2, color="#4C72B0")
            ax2.set_title(f"Top features — {target}", fontsize=10)
            ax2.set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig("treatment_results.png", dpi=130, bbox_inches="tight")
    print("\n  Plot saved → treatment_results.png")
    plt.show()


# ──────────────────────────────────────────────
# 5.  SINGLE-PATIENT RECOMMENDATION
# ──────────────────────────────────────────────

def recommend(patient_dict, results, df):
    """
    Given a new patient's data, return personalised treatment recommendations.
    patient_dict keys must match the 12 feature columns.
    """
    cat_map = {
        "activity_level": {"sedentary": 0, "light": 1, "moderate": 2, "active": 3},
        "smoking":        {"no": 0, "yes": 1},
        "diet_quality":   {"average": 0, "good": 1, "poor": 2},
        "family_history": {"no": 0, "yes": 1},
    }
    row = patient_dict.copy()
    for col, mapping in cat_map.items():
        row[col] = mapping.get(str(row[col]).lower(), 0)

    feature_cols = results["medication"]["feature_cols"]
    X_new = pd.DataFrame([row])[feature_cols]

    # Scale using training distribution stats
    means = df[["age","bmi","hba1c","glucose","blood_pressure",
                "cholesterol","insulin","diabetes_duration"]].mean()
    stds  = df[["age","bmi","hba1c","glucose","blood_pressure",
                "cholesterol","insulin","diabetes_duration"]].std()
    for c in means.index:
        X_new[c] = (X_new[c] - means[c]) / stds[c]

    print("\n" + "━"*50)
    print("  PERSONALISED TREATMENT RECOMMENDATION")
    print("━"*50)
    for target, res in results.items():
        model = res["model"]
        pred  = model.predict(X_new)[0]
        proba = model.predict_proba(X_new)[0]
        label = res["label_map"][pred]
        conf  = proba[pred] * 100
        print(f"  {target:<18}: {label:<25} (confidence {conf:.1f}%)")
    print("━"*50)


# ──────────────────────────────────────────────
# 6.  MAIN
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating dataset …")
    df = generate_dataset(1000)
    df.to_csv("diabetes_dataset.csv", index=False)
    print(f"  Saved → diabetes_dataset.csv  ({len(df)} rows, {len(df.columns)} cols)")
    print("\nDataset preview:")
    print(df.head(3).to_string())
    print(f"\nLabel distribution:\n{df['medication'].value_counts().to_string()}")

    print("\nPreprocessing …")
    X, y_all, label_maps, feature_cols = preprocess(df)

    print("\nTraining models …")
    results = train_and_evaluate(X, y_all, label_maps, feature_cols)

    print("\nGenerating plots …")
    plot_results(results, df)

    # ── Demo: recommend treatment for a new patient ──────────────────────
    new_patient = {
        "age": 52,
        "bmi": 31.4,
        "hba1c": 8.2,
        "glucose": 185,
        "blood_pressure": 95,
        "cholesterol": 220,
        "insulin": 18.0,
        "diabetes_duration": 6,
        "activity_level": "sedentary",
        "smoking": "no",
        "diet_quality": "poor",
        "family_history": "yes",
    }
    recommend(new_patient, results, df)
