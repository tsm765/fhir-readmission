"""
SUNDAY — Streamlit Dashboard
==============================
FHIR Readmission Risk Dashboard

Run with:
    streamlit run dashboard.py

Reads from:
    data/features.csv
    data/patients.csv
    data/encounters.csv
    models/xgb_model.pkl
    models/feature_names.json
"""

import json
import joblib
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

warnings.filterwarnings("ignore")

# ── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FHIR Readmission Risk",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
RISK_COLORS = {"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444"}

FEATURE_DISPLAY = {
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


# ── DATA LOADING ─────────────────────────────────────────────────────────────
@st.cache_data
def load_features():
    df = pd.read_csv("data/features.csv")
    # Ensure risk_label exists and is ordered
    if "risk_label" not in df.columns:
        df["risk_label"] = pd.cut(
            df["risk_score"],
            bins=[0, 0.33, 0.66, 1.0],
            labels=["Low", "Medium", "High"]
        )
    df["risk_label"] = df["risk_label"].astype(str)
    return df


@st.cache_data
def load_patients():
    return pd.read_csv("data/patients.csv")


@st.cache_data
def load_encounters():
    return pd.read_csv("data/encounters.csv", parse_dates=["start_date", "end_date"])


@st.cache_resource
def load_model():
    model = joblib.load("models/xgb_model.pkl")
    with open("models/feature_names.json") as f:
        feature_names = json.load(f)
    return model, feature_names


def check_data_available():
    required = [
        "data/features.csv",
        "data/patients.csv",
        "data/encounters.csv",
        "models/xgb_model.pkl",
        "models/feature_names.json",
    ]
    missing = [p for p in required if not Path(p).exists()]
    return missing


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
def render_sidebar(df):
    st.sidebar.markdown(
        "<div style='font-size:2.2em;margin-bottom:4px'>🏥</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.title("Filters")
    st.sidebar.markdown("---")

    # Risk level filter
    risk_options = ["All", "High", "Medium", "Low"]
    selected_risk = st.sidebar.selectbox("Risk Level", risk_options)

    # Age range filter
    age_min = int(df["age"].min()) if df["age"].notna().any() else 0
    age_max = int(df["age"].max()) if df["age"].notna().any() else 100
    age_range = st.sidebar.slider(
        "Age Range",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max),
    )

    # Gender filter
    gender_options = ["All", "Male", "Female / Other"]
    selected_gender = st.sidebar.selectbox("Gender", gender_options)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Dataset**")
    st.sidebar.metric("Total Encounters", len(df))
    st.sidebar.metric("Unique Patients", df["patient_id"].nunique())

    high_count = (df["risk_label"] == "High").sum()
    st.sidebar.metric("High Risk", high_count)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Built with:** HAPI FHIR · Python · XGBoost · Streamlit\n\n"
        "**Data:** Synthetic patients — HAPI public server"
    )

    return selected_risk, age_range, selected_gender


def apply_filters(df, selected_risk, age_range, selected_gender):
    filtered = df.copy()

    if selected_risk != "All":
        filtered = filtered[filtered["risk_label"] == selected_risk]

    filtered = filtered[
        (filtered["age"] >= age_range[0]) &
        (filtered["age"] <= age_range[1])
    ]

    if selected_gender == "Male":
        filtered = filtered[filtered["gender_male"] == 1]
    elif selected_gender == "Female / Other":
        filtered = filtered[filtered["gender_male"] == 0]

    return filtered


# ── HEADER ────────────────────────────────────────────────────────────────────
def render_header():
    st.title("🏥 FHIR Readmission Risk Dashboard")
    st.markdown(
        "Predicting 30-day hospital readmission risk using FHIR patient data · "
        "Built on the HAPI public FHIR R4 server"
    )
    st.markdown("---")


# ── KPI METRICS ROW ──────────────────────────────────────────────────────────
def render_kpis(df, df_filtered):
    col1, col2, col3, col4, col5 = st.columns(5)

    total      = len(df_filtered)
    high_risk  = (df_filtered["risk_label"] == "High").sum()
    med_risk   = (df_filtered["risk_label"] == "Medium").sum()
    low_risk   = (df_filtered["risk_label"] == "Low").sum()
    avg_score  = df_filtered["risk_score"].mean() if len(df_filtered) > 0 else 0

    col1.metric("Encounters (filtered)", total, f"{total - len(df)} vs unfiltered")
    col2.metric("🔴 High Risk",   high_risk,  f"{high_risk/max(total,1)*100:.0f}%")
    col3.metric("🟡 Medium Risk", med_risk,   f"{med_risk/max(total,1)*100:.0f}%")
    col4.metric("🟢 Low Risk",    low_risk,   f"{low_risk/max(total,1)*100:.0f}%")
    col5.metric("Avg Risk Score", f"{avg_score:.2f}", help="0 = no risk, 1 = certain readmission")

    st.markdown("---")


# ── RISK DISTRIBUTION CHART ──────────────────────────────────────────────────
def render_risk_distribution(df_filtered):
    st.subheader("📊 Risk Score Distribution")

    col1, col2 = st.columns(2)

    with col1:
        # Histogram of raw risk scores
        fig = px.histogram(
            df_filtered,
            x="risk_score",
            nbins=30,
            color_discrete_sequence=["#6366f1"],
            title="Risk Score Distribution",
            labels={"risk_score": "Readmission Risk Score", "count": "Encounters"},
            template="plotly_white",
        )
        fig.update_layout(showlegend=False, margin=dict(t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Donut chart of risk categories
        risk_counts = df_filtered["risk_label"].value_counts().reset_index()
        risk_counts.columns = ["Risk Level", "Count"]

        # Ensure consistent ordering
        order = ["High", "Medium", "Low"]
        risk_counts["Risk Level"] = pd.Categorical(
            risk_counts["Risk Level"], categories=order, ordered=True
        )
        risk_counts = risk_counts.sort_values("Risk Level")

        fig2 = px.pie(
            risk_counts,
            names="Risk Level",
            values="Count",
            hole=0.45,
            color="Risk Level",
            color_discrete_map=RISK_COLORS,
            title="Risk Category Breakdown",
            template="plotly_white",
        )
        fig2.update_traces(textposition="outside", textinfo="percent+label")
        fig2.update_layout(showlegend=False, margin=dict(t=40, b=20))
        st.plotly_chart(fig2, use_container_width=True)


# ── FEATURE IMPORTANCE CHART ─────────────────────────────────────────────────
def render_feature_importance(model, feature_names):
    st.subheader("🔍 What Drives Readmission Risk?")

    importances = model.feature_importances_
    feat_df = pd.DataFrame({
        "Feature": [FEATURE_DISPLAY.get(f, f) for f in feature_names],
        "Importance": importances,
    }).sort_values("Importance", ascending=True)

    fig = px.bar(
        feat_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Teal",
        template="plotly_white",
        title="XGBoost Feature Importance",
        labels={"Importance": "Importance Score", "Feature": ""},
    )
    fig.update_layout(
        coloraxis_showscale=False,
        margin=dict(l=200, t=50, b=20),
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── PATIENT TABLE ─────────────────────────────────────────────────────────────
def render_patient_table(df_filtered, df_patients):
    st.subheader("👥 Patient Risk List")

    # Join with patient names for display
    df_patients_slim = df_patients[["patient_id", "name", "gender"]].copy()
    df_patients_slim["patient_id"] = df_patients_slim["patient_id"].astype(str).str.strip()

    display_df = df_filtered.copy()
    display_df["patient_id"] = display_df["patient_id"].astype(str).str.strip()
    display_df = display_df.merge(df_patients_slim, on="patient_id", how="left")

    # Select and rename columns for display
    display_df = display_df[[
        "patient_id", "name", "gender", "age",
        "los_days", "prior_admissions", "comorbidity_count",
        "risk_score", "risk_label"
    ]].rename(columns={
        "patient_id":       "Patient ID",
        "name":             "Name",
        "gender":           "Gender",
        "age":              "Age",
        "los_days":         "LOS (days)",
        "prior_admissions": "Prior Admissions",
        "comorbidity_count":"Comorbidities",
        "risk_score":       "Risk Score",
        "risk_label":       "Risk Level",
    })

    display_df["Risk Score"] = display_df["Risk Score"].round(3)
    display_df = display_df.sort_values("Risk Score", ascending=False).reset_index(drop=True)

    # Color-code the Risk Level column
    def color_risk(val):
        colors = {"High": "background-color: #fee2e2; color: #991b1b",
                  "Medium": "background-color: #fef3c7; color: #92400e",
                  "Low": "background-color: #d1fae5; color: #065f46"}
        return colors.get(str(val), "")

    styled = display_df.style.map(color_risk, subset=["Risk Level"])
    st.dataframe(styled, use_container_width=True, height=400)

    # Download button
    csv = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Patient Risk List (CSV)",
        csv,
        "readmission_risk_list.csv",
        "text/csv",
    )


# ── ROC CURVE ─────────────────────────────────────────────────────────────────
def render_roc_section(model, feature_names):
    """Re-render ROC curve natively in Plotly — fixes legend cutoff on all screen sizes."""
    st.subheader("📈 Model Performance — ROC Curve")

    from sklearn.metrics import roc_curve, roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    try:
        df_feat = pd.read_csv("data/features.csv")
        target_col = "readmitted_30d"

        if target_col not in df_feat.columns:
            st.info("Readmission labels not found in features.csv.")
            return

        X = df_feat[feature_names].values
        y = df_feat[target_col].values

        if len(set(y)) < 2:
            st.info("Only one class present in labels — ROC curve requires both positive and negative examples.")
            return

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42,
            stratify=y if (y == 1).sum() >= 5 else None
        )

        # XGBoost scores from saved model
        xgb_probs = model.predict_proba(X_test)[:, 1]
        fpr_xg, tpr_xg, _ = roc_curve(y_test, xgb_probs)
        auc_xg = roc_auc_score(y_test, xgb_probs)

        # Logistic Regression — refit for display
        scaler = StandardScaler()
        logreg = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
        logreg.fit(scaler.fit_transform(X_train), y_train)
        lr_probs = logreg.predict_proba(scaler.transform(X_test))[:, 1]
        fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probs)
        auc_lr = roc_auc_score(y_test, lr_probs)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr_lr, y=tpr_lr, mode="lines",
            name=f"Logistic Regression (AUC = {auc_lr:.3f})",
            line=dict(color="#6366f1", width=2, dash="dash"),
        ))
        fig.add_trace(go.Scatter(
            x=fpr_xg, y=tpr_xg, mode="lines",
            name=f"XGBoost (AUC = {auc_xg:.3f})",
            line=dict(color="#10b981", width=3),
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Random classifier (AUC = 0.500)",
            line=dict(color="#9ca3af", width=1, dash="dot"),
        ))
        fig.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            legend=dict(
                x=0.35, y=0.08,
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="#e5e7eb",
                borderwidth=1,
            ),
            template="plotly_white",
            height=480,
            margin=dict(t=20, b=40, l=60, r=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.warning(f"Could not render ROC curve: {e}")


# ── CLINICAL CONTEXT ──────────────────────────────────────────────────────────
def render_clinical_context():
    st.subheader("🇫🇮 Clinical Relevance — Finnish Wellbeing Counties")
    st.markdown("""
    Hospital readmissions within 30 days of discharge are a primary quality and cost indicator
    tracked by Finnish wellbeing counties (*hyvinvointialueet*). Unnecessary readmissions strain
    resources and often signal gaps in discharge planning or follow-up care — issues that the
    2023 wellbeing county reform was designed to address through better care coordination.

    This dashboard demonstrates an end-to-end FHIR-based readmission prediction pipeline
    directly applicable to the infrastructure being built under Finland's EHDS (European Health
    Data Space) commitments and the Aurora region pilot. Patient data in Kanta and cross-provider
    FHIR APIs would flow through exactly this kind of pipeline — pulling Encounter, Patient, and
    Condition resources, engineering clinical features, and surfacing risk scores to care
    coordinators before a patient is discharged.

    **A note on model performance:** This model is trained on synthetic data from the public HAPI
    FHIR server, which has sparse and inconsistent encounter dates — a known limitation of public
    demo servers. The XGBoost AUC of 0.996 reflects overfitting on a small dataset (165 rows,
    small test split) and should not be interpreted as a real-world performance estimate. The
    logistic regression AUC of 0.715 is more representative of what a baseline model achieves
    on limited synthetic data. On real EHR data with thousands of patients, both the data quality
    and predictive performance would improve substantially. The value of this project lies in the
    architecture — FHIR extraction, cohort linkage, feature engineering, and clinical
    communication — not the synthetic AUC number.
    """)


# ── INDIVIDUAL PATIENT LOOKUP ─────────────────────────────────────────────────
def render_patient_lookup(df, df_patients):
    st.subheader("🔎 Individual Patient Risk Lookup")

    # Let user pick a patient ID from a dropdown
    patient_ids = sorted(df["patient_id"].astype(str).unique())
    selected_pid = st.selectbox("Select Patient ID", patient_ids)

    patient_rows = df[df["patient_id"].astype(str) == selected_pid]

    if patient_rows.empty:
        st.warning("No data found for this patient.")
        return

    # Get latest encounter for this patient
    row = patient_rows.sort_values("risk_score", ascending=False).iloc[0]

    # Patient name
    pat_info = df_patients[df_patients["patient_id"].astype(str) == selected_pid]
    name = pat_info["name"].values[0] if len(pat_info) > 0 else "Unknown"

    risk_label = str(row["risk_label"])
    risk_color = RISK_COLORS.get(risk_label, "#6b7280")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown(f"### {name}")
        st.markdown(f"**Patient ID:** `{selected_pid}`")
        st.markdown(f"**Age:** {int(row['age'])} years")
        st.markdown(f"**Gender:** {'Male' if row['gender_male'] == 1 else 'Female / Other'}")
        st.markdown(f"**Prior Admissions:** {int(row['prior_admissions'])}")
        st.markdown(f"**Length of Stay:** {row['los_days']:.0f} days")
        st.markdown(f"**Comorbidities:** {int(row['comorbidity_count'])}")

        # Risk badge
        st.markdown(
            f"<div style='background:{risk_color};color:white;padding:10px 20px;"
            f"border-radius:8px;text-align:center;font-size:1.2em;font-weight:bold;"
            f"margin-top:16px'>{risk_label} Risk — {row['risk_score']:.1%}</div>",
            unsafe_allow_html=True,
        )

    with col2:
        # Gauge chart for risk score
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=float(row["risk_score"]) * 100,
            number={"suffix": "%", "font": {"size": 28}},
            title={"text": "30-Day Readmission Risk"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": risk_color},
                "steps": [
                    {"range": [0,  33], "color": "#d1fae5"},
                    {"range": [33, 66], "color": "#fef3c7"},
                    {"range": [66, 100],"color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#1f2937", "width": 3},
                    "thickness": 0.75,
                    "value": float(row["risk_score"]) * 100,
                },
            },
        ))
        fig.update_layout(height=280, margin=dict(t=30, b=10, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

    # Condition flags for this patient
    flags = {
        "Diabetes":          row.get("has_diabetes", 0),
        "Heart Disease":     row.get("has_heart_disease", 0),
        "COPD":              row.get("has_copd", 0),
        "Cancer":            row.get("has_cancer", 0),
        "Mental Health":     row.get("has_mental_health", 0),
    }
    active = [k for k, v in flags.items() if v == 1]
    if active:
        st.markdown("**Flagged Conditions:** " + " · ".join(
            [f"<span style='background:#fee2e2;color:#991b1b;padding:2px 8px;"
             f"border-radius:4px;font-size:0.9em'>{c}</span>" for c in active]
        ), unsafe_allow_html=True)
    else:
        st.markdown("**Flagged Conditions:** None in dataset")


# ── MAIN APP ──────────────────────────────────────────────────────────────────
def main():
    render_header()

    # Check all required files exist
    missing = check_data_available()
    if missing:
        st.error("**Missing required files.** Run the pipeline first:")
        st.code("python fhir_pipeline_linked_v2.py\npython fhir_model_fixed_v2.py")
        st.markdown("Missing:")
        for f in missing:
            st.markdown(f"- `{f}`")
        st.stop()

    # Load everything
    df          = load_features()
    df_patients = load_patients()
    df_enc      = load_encounters()
    model, feature_names = load_model()

    # Sidebar filters
    selected_risk, age_range, selected_gender = render_sidebar(df)
    df_filtered = apply_filters(df, selected_risk, age_range, selected_gender)

    if len(df_filtered) == 0:
        st.warning("No encounters match the current filters. Try adjusting the sidebar.")
        st.stop()

    # ── Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Overview",
        "👥 Patient List",
        "🔎 Individual Patient",
        "📈 Model Performance",
    ])

    with tab1:
        render_kpis(df, df_filtered)
        render_risk_distribution(df_filtered)
        st.markdown("---")
        render_feature_importance(model, feature_names)
        st.markdown("---")
        render_clinical_context()

    with tab2:
        render_patient_table(df_filtered, df_patients)

    with tab3:
        render_patient_lookup(df, df_patients)

    with tab4:
        render_roc_section(model, feature_names)
        st.markdown("---")
        st.subheader("Model Details")
        col1, col2 = st.columns(2)
        col1.markdown("""
        **Algorithm:** XGBoost (Gradient Boosted Trees)

        **Baseline:** Logistic Regression

        **Features:** 13 clinical features from FHIR

        **Label:** New encounter within 30 days of discharge
        """)
        col2.markdown("""
        **Training data:** HAPI FHIR public synthetic server

        **Sample size:** ~165 encounters

        **Logistic Regression AUC:** 0.715

        **XGBoost AUC:** 0.996 ⚠️ *(small dataset — see clinical context)*
        """)


if __name__ == "__main__":
    main()
