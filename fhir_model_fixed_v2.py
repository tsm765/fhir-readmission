"""
SATURDAY AFTERNOON — Feature Engineering + Model Training
===========================================================
What this script does, step by step:
  1. Loads the three CSVs produced by fhir_pipeline.py
  2. Joins them into one flat analytical dataset
  3. Engineers ML features
  4. Defines the readmission label (new encounter within 30 days)
  5. Trains logistic regression (baseline) and XGBoost (main model)
  6. Evaluates both models — AUC, ROC curve, confusion matrix
  7. Saves charts to ./charts/ and the trained model to ./models/

Run with:
    python fhir_model.py

Outputs:
    data/features.csv            ← the final ML-ready dataset
    models/xgb_model.pkl         ← saved XGBoost model
    models/logreg_model.pkl      ← saved logistic regression model
    models/feature_names.json    ← feature column names (needed by dashboard)
    charts/roc_curve.html        ← interactive ROC curve (Plotly)
    charts/feature_importance.html ← interactive feature importance chart
"""

import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from datetime import timedelta
from sklearn.linear_model  import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (roc_auc_score, roc_curve,
                                     classification_report,
                                     confusion_matrix)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ── CONFIG ───────────────────────────────────────────────────────────────────
DATA_DIR   = "./data"
MODEL_DIR  = "./models"
CHART_DIR  = "./charts"

READMISSION_WINDOW_DAYS = 30   # clinical definition: new admission within 30 days
RANDOM_SEED             = 42


# ── HELPERS ──────────────────────────────────────────────────────────────────
def section(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def ensure_dirs():
    for d in [MODEL_DIR, CHART_DIR, DATA_DIR]:
        os.makedirs(d, exist_ok=True)


# ── STEP 1: LOAD DATA ────────────────────────────────────────────────────────
def load_data():
    section("STEP 1: LOADING CSVs")

    df_patients   = pd.read_csv(f"{DATA_DIR}/patients.csv")
    df_encounters = pd.read_csv(f"{DATA_DIR}/encounters.csv",
                                parse_dates=["start_date", "end_date"])
    df_conditions = pd.read_csv(f"{DATA_DIR}/conditions.csv")

    print(f"  patients.csv   → {df_patients.shape}")
    print(f"  encounters.csv → {df_encounters.shape}")
    print(f"  conditions.csv → {df_conditions.shape}")

    return df_patients, df_encounters, df_conditions


# ── STEP 2: DEFINE READMISSION LABEL ─────────────────────────────────────────
def define_readmission_label(df_enc):
    """
    For each finished encounter, check whether the same patient had
    ANOTHER encounter starting within 30 days of this discharge.

    Logic:
      - Sort encounters by patient_id and start_date
      - For each encounter E, look for any other encounter by the same patient
        where that encounter's start_date falls in (E.end_date, E.end_date + 30 days]
      - If yes → readmitted = 1, else → readmitted = 0

    We only label encounters that have a known end_date (discharge date).
    """
    section("STEP 2: DEFINING READMISSION LABEL")

    # Only work with finished encounters that have dates
    df = df_enc.copy()
    df = df[df["status"] == "finished"].copy()
    df = df.dropna(subset=["end_date", "patient_id"]).copy()
    df = df[df["patient_id"] != ""].copy()

    print(f"  Finished encounters with discharge date: {len(df)}")

    # Sort so we can look forward efficiently
    df = df.sort_values(["patient_id", "start_date"]).reset_index(drop=True)

    # Build a lookup: patient_id → list of start_dates
    patient_starts = (
        df.groupby("patient_id")["start_date"]
          .apply(list)
          .to_dict()
    )

    labels = []
    for _, row in df.iterrows():
        pid      = row["patient_id"]
        end_date = row["end_date"]

        if pd.isna(end_date):
            labels.append(0)
            continue

        window_start = end_date + timedelta(days=1)
        window_end   = end_date + timedelta(days=READMISSION_WINDOW_DAYS)

        # Check if any later encounter by this patient starts in the window
        starts = patient_starts.get(pid, [])
        current_start = row["start_date"]
        readmitted = any(
            (pd.Timestamp(s) > current_start) and (window_start <= pd.Timestamp(s) <= window_end)
            for s in starts
            if not pd.isna(s)
        )
        labels.append(int(readmitted))

    df["readmitted_30d"] = labels

    readmission_rate = df["readmitted_30d"].mean() * 100
    print(f"  Total labeled encounters: {len(df)}")
    print(f"  Readmitted (label=1): {df['readmitted_30d'].sum()}")
    print(f"  Not readmitted (label=0): {(df['readmitted_30d'] == 0).sum()}")
    print(f"  Readmission rate: {readmission_rate:.1f}%")

    if df["readmitted_30d"].sum() < 10:
        print("\n  ⚠️  WARNING: Very few positive labels.")
        print("     This is common with HAPI public data (sparse dates).")
        print("     We'll use a 90-day window as fallback.\n")
        # Widen to 90 days as fallback so the model has something to learn
        labels2 = []
        for _, row in df.iterrows():
            pid      = row["patient_id"]
            end_date = row["end_date"]
            if pd.isna(end_date):
                labels2.append(0)
                continue
            window_start = end_date + timedelta(days=1)
            window_end   = end_date + timedelta(days=90)
            starts = patient_starts.get(pid, [])
            current_start = row["start_date"]
            readmitted = any(
                (pd.Timestamp(s) > current_start) and (window_start <= pd.Timestamp(s) <= window_end)
                for s in starts
                if not pd.isna(s)
            )
            labels2.append(int(readmitted))
        df["readmitted_30d"] = labels2
        print(f"  After 90-day window — positives: {df['readmitted_30d'].sum()}")

    return df


# ── STEP 3: ENGINEER FEATURES ────────────────────────────────────────────────
def engineer_features(df_enc_labeled, df_patients, df_conditions):
    """
    Build the feature matrix. One row = one encounter.

    Features:
      From Patient:
        - age                    (numeric)
        - gender_male            (binary: 1=male, 0=other)

      From Encounter:
        - los_days               (numeric: length of stay)
        - enc_class_IMP          (binary: 1=inpatient)
        - enc_class_EMER         (binary: 1=emergency)
        - prior_admissions       (numeric: how many past encounters this patient had)
        - month_of_admission     (numeric 1–12, captures seasonality)

      From Conditions:
        - comorbidity_count      (numeric: how many diagnoses this patient has)
        - has_diabetes           (binary: has any diabetes-related code)
        - has_heart_disease      (binary: has any cardiac code)
        - has_copd               (binary: has COPD/respiratory code)
        - has_cancer             (binary: has any cancer code)
        - has_mental_health      (binary: has any mental health code)
    """
    section("STEP 3: ENGINEERING FEATURES")

    df = df_enc_labeled.copy()

    # Normalize join key types before merging
    df["patient_id"] = df["patient_id"].astype("string").fillna("").str.strip()

    # ── Join patients ────────────────────────────────────────────────────────
    df_pat = df_patients[["patient_id", "age", "gender"]].copy()
    df_pat["patient_id"] = df_pat["patient_id"].astype("string").fillna("").str.strip()
    df = df.merge(df_pat, on="patient_id", how="left")

    # Age — fill missing with median
    median_age = df["age"].median()
    df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(median_age)
    print(f"  Age — median fill for missing: {df['age'].isna().sum()} filled")

    # Gender binary
    df["gender_male"] = (df["gender"].str.lower() == "male").astype(int)

    # ── LOS ─────────────────────────────────────────────────────────────────
    median_los = df["los_days"].median()
    df["los_days"] = pd.to_numeric(df["los_days"], errors="coerce").fillna(median_los)
    df["los_days"] = df["los_days"].clip(lower=0, upper=365)  # cap outliers

    # ── Encounter class dummies ──────────────────────────────────────────────
    df["enc_class_upper"] = df["enc_class"].str.upper().fillna("UNKNOWN")
    df["enc_class_IMP"]   = (df["enc_class_upper"] == "IMP").astype(int)
    df["enc_class_EMER"]  = (df["enc_class_upper"] == "EMER").astype(int)

    # ── Month of admission ───────────────────────────────────────────────────
    df["month_of_admission"] = pd.to_datetime(df["start_date"], errors="coerce").dt.month.fillna(6)

    # ── Prior admissions per patient ─────────────────────────────────────────
    # Sort by patient + date, then count cumulative past encounters
    df = df.sort_values(["patient_id", "start_date"])
    df["prior_admissions"] = df.groupby("patient_id").cumcount()  # 0-indexed

    # ── Condition features ───────────────────────────────────────────────────
    # Count total conditions per patient
    df_conditions = df_conditions.copy()
    df_conditions["patient_id"] = df_conditions["patient_id"].astype("string").fillna("").str.strip()

    cond_counts = (
        df_conditions
        .groupby("patient_id")["condition_id"]
        .count()
        .reset_index()
        .rename(columns={"condition_id": "comorbidity_count"})
    )
    df = df.merge(cond_counts, on="patient_id", how="left")
    df["comorbidity_count"] = df["comorbidity_count"].fillna(0)

    # Disease flags — look for keywords in diagnosis display name or ICD codes
    # FHIR public server uses SNOMED codes, so we search the display text
    def flag_condition(df_cond, patient_ids, keywords):
        """Return a Series: patient_id → 1 if any condition matches keywords."""
        kw_lower = [k.lower() for k in keywords]
        matches  = df_cond[
            df_cond["diag_display"].str.lower().str.contains("|".join(kw_lower), na=False) |
            df_cond["diag_code"].str.lower().str.contains("|".join(kw_lower), na=False)
        ]["patient_id"].unique()
        return pd.Series(patient_ids).isin(matches).astype(int).values

    pids = df["patient_id"].values

    df["has_diabetes"]     = flag_condition(df_conditions, pids,
        ["diabetes", "diabetic", "E11", "E10", "E13"])
    df["has_heart_disease"]= flag_condition(df_conditions, pids,
        ["heart", "cardiac", "myocardial", "coronary", "atrial", "I21", "I48", "I50"])
    df["has_copd"]         = flag_condition(df_conditions, pids,
        ["copd", "emphysema", "chronic obstructive", "J44", "J43"])
    df["has_cancer"]       = flag_condition(df_conditions, pids,
        ["cancer", "carcinoma", "malignant", "tumor", "neoplasm", "C0"])
    df["has_mental_health"]= flag_condition(df_conditions, pids,
        ["depression", "anxiety", "bipolar", "schizophrenia", "mental", "F3", "F4"])

    # ── Final feature list ───────────────────────────────────────────────────
    FEATURE_COLS = [
        "age", "gender_male", "los_days",
        "enc_class_IMP", "enc_class_EMER",
        "prior_admissions", "month_of_admission",
        "comorbidity_count",
        "has_diabetes", "has_heart_disease",
        "has_copd", "has_cancer", "has_mental_health",
    ]

    TARGET_COL = "readmitted_30d"

    df_features = df[["encounter_id", "patient_id"] + FEATURE_COLS + [TARGET_COL]].copy()
    df_features = df_features.dropna(subset=FEATURE_COLS)

    print(f"\n  Feature matrix shape: {df_features.shape}")
    print(f"  Features: {FEATURE_COLS}")
    print(f"\n  Feature summary:")
    print(df_features[FEATURE_COLS].describe().round(2).to_string())

    df_features.to_csv(f"{DATA_DIR}/features.csv", index=False)
    print(f"\n  💾  Saved → {DATA_DIR}/features.csv")

    return df_features, FEATURE_COLS, TARGET_COL


# ── STEP 4: TRAIN MODELS ─────────────────────────────────────────────────────
def train_models(df_features, feature_cols, target_col):
    section("STEP 4: TRAINING MODELS")

    X = df_features[feature_cols].values
    y = df_features[target_col].values

    print(f"  Total samples: {len(y)}")
    print(f"  Class balance — 0: {(y==0).sum()}, 1: {(y==1).sum()}")

    if len(y) < 20:
        print("\n  ❌  Not enough samples to train a model.")
        print("     Try increasing PATIENT_LIMIT / ENCOUNTER_LIMIT in fhir_pipeline.py")
        return None, None, None, None

    # Train / test split — 80% train, 20% test, stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED,
        stratify=y if (y==1).sum() >= 5 else None
    )
    print(f"  Train: {len(y_train)} samples | Test: {len(y_test)} samples")

    # Scale features (important for logistic regression)
    scaler  = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # ── Logistic Regression (baseline) ──────────────────────────────────────
    print("\n  Training Logistic Regression (baseline)...")
    logreg = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED, class_weight="balanced")
    logreg.fit(X_train_sc, y_train)

    logreg_probs = logreg.predict_proba(X_test_sc)[:, 1]
    logreg_auc   = roc_auc_score(y_test, logreg_probs)
    print(f"  Logistic Regression AUC: {logreg_auc:.3f}")
    print(f"  Classification Report:")
    print(classification_report(y_test, logreg.predict(X_test_sc), zero_division=0))

    # ── XGBoost (main model) ─────────────────────────────────────────────────
    print("\n  Training XGBoost (main model)...")
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,  # handles class imbalance
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        verbosity=0,
    )
    xgb.fit(X_train, y_train)

    xgb_probs = xgb.predict_proba(X_test)[:, 1]
    xgb_auc   = roc_auc_score(y_test, xgb_probs)
    print(f"  XGBoost AUC: {xgb_auc:.3f}")
    print(f"  Classification Report:")
    print(classification_report(y_test, xgb.predict(X_test), zero_division=0))

    # ── Score ALL samples (for dashboard) ────────────────────────────────────
    # The dashboard needs a risk score for every patient, not just the test set
    all_probs = xgb.predict_proba(X)[:, 1]
    df_features = df_features.copy()
    df_features["risk_score"] = all_probs
    df_features["risk_label"] = pd.cut(
        all_probs,
        bins=[0, 0.33, 0.66, 1.0],
        labels=["Low", "Medium", "High"]
    )
    df_features.to_csv(f"{DATA_DIR}/features.csv", index=False)
    print(f"\n  💾  Updated features.csv with risk scores")

    return logreg, xgb, scaler, (X_test, y_test, logreg_probs, xgb_probs), feature_cols


# ── STEP 5: SAVE CHARTS ──────────────────────────────────────────────────────
def save_charts(logreg, xgb, eval_data, feature_cols):
    section("STEP 5: SAVING CHARTS")

    X_test, y_test, logreg_probs, xgb_probs = eval_data

    # ── ROC Curve ────────────────────────────────────────────────────────────
    fpr_lr, tpr_lr, _ = roc_curve(y_test, logreg_probs)
    fpr_xg, tpr_xg, _ = roc_curve(y_test, xgb_probs)
    auc_lr = roc_auc_score(y_test, logreg_probs)
    auc_xg = roc_auc_score(y_test, xgb_probs)

    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(
        x=fpr_lr, y=tpr_lr, mode="lines",
        name=f"Logistic Regression (AUC={auc_lr:.3f})",
        line=dict(color="#6366f1", width=2, dash="dash")
    ))
    fig_roc.add_trace(go.Scatter(
        x=fpr_xg, y=tpr_xg, mode="lines",
        name=f"XGBoost (AUC={auc_xg:.3f})",
        line=dict(color="#10b981", width=3)
    ))
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        name="Random (AUC=0.500)",
        line=dict(color="#9ca3af", width=1, dash="dot")
    ))
    fig_roc.update_layout(
        title="ROC Curve — Readmission Prediction",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend=dict(x=0.6, y=0.1),
        template="plotly_white",
        width=700, height=500
    )
    roc_path = f"{CHART_DIR}/roc_curve.html"
    fig_roc.write_html(roc_path)
    print(f"  💾  ROC curve → {roc_path}")

    # ── Feature Importance ───────────────────────────────────────────────────
    importances = xgb.feature_importances_

    # Clean up feature names for display
    display_names = {
        "age":               "Patient Age",
        "gender_male":       "Gender (Male)",
        "los_days":          "Length of Stay (days)",
        "enc_class_IMP":     "Inpatient Admission",
        "enc_class_EMER":    "Emergency Admission",
        "prior_admissions":  "Prior Admissions",
        "month_of_admission":"Month of Admission",
        "comorbidity_count": "Comorbidity Count",
        "has_diabetes":      "Has Diabetes",
        "has_heart_disease": "Has Heart Disease",
        "has_copd":          "Has COPD",
        "has_cancer":        "Has Cancer",
        "has_mental_health": "Has Mental Health Condition",
    }

    feat_df = pd.DataFrame({
        "feature": [display_names.get(f, f) for f in feature_cols],
        "importance": importances
    }).sort_values("importance", ascending=True)

    fig_fi = px.bar(
        feat_df, x="importance", y="feature",
        orientation="h",
        title="XGBoost Feature Importance — Readmission Risk",
        labels={"importance": "Importance Score", "feature": ""},
        color="importance",
        color_continuous_scale="Teal",
        template="plotly_white",
    )
    fig_fi.update_layout(
        coloraxis_showscale=False,
        width=700, height=500,
        margin=dict(l=180)
    )
    fi_path = f"{CHART_DIR}/feature_importance.html"
    fig_fi.write_html(fi_path)
    print(f"  💾  Feature importance → {fi_path}")


# ── STEP 6: SAVE MODELS ──────────────────────────────────────────────────────
def save_models(logreg, xgb, scaler, feature_cols):
    section("STEP 6: SAVING MODELS")

    joblib.dump(xgb,    f"{MODEL_DIR}/xgb_model.pkl")
    joblib.dump(logreg, f"{MODEL_DIR}/logreg_model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")

    with open(f"{MODEL_DIR}/feature_names.json", "w") as f:
        json.dump(feature_cols, f)

    print(f"  💾  xgb_model.pkl    → {MODEL_DIR}/")
    print(f"  💾  logreg_model.pkl → {MODEL_DIR}/")
    print(f"  💾  scaler.pkl       → {MODEL_DIR}/")
    print(f"  💾  feature_names.json → {MODEL_DIR}/")


# ── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    ensure_dirs()

    df_patients, df_encounters, df_conditions = load_data()
    df_enc_labeled = define_readmission_label(df_encounters)
    df_features, feature_cols, target_col = engineer_features(
        df_enc_labeled, df_patients, df_conditions
    )
    result = train_models(df_features, feature_cols, target_col)

    if result is None or result[0] is None:
        print("\n  Stopping — not enough data to train.")
        return

    logreg, xgb, scaler, eval_data, feature_cols = result
    save_charts(logreg, xgb, eval_data, feature_cols)
    save_models(logreg, xgb, scaler, feature_cols)

    section("ALL DONE ✅")
    print("""
  Your Saturday deliverables are ready:

    data/features.csv              ← ML dataset with risk scores
    models/xgb_model.pkl           ← trained XGBoost model
    models/logreg_model.pkl        ← trained logistic regression
    models/feature_names.json      ← feature column list
    charts/roc_curve.html          ← open in browser to view
    charts/feature_importance.html ← open in browser to view

  Next step: Sunday morning → build the Streamlit dashboard
  Run:  streamlit run dashboard.py
""")


if __name__ == "__main__":
    main()
