"""
SATURDAY MORNING — FHIR Data Pipeline (Linked Cohort, Patient-by-ID)
====================================================================
What this script does, step by step:
  1. Connects to HAPI FHIR public server
  2. Pulls Encounter resources first
  3. Builds a linked patient cohort from those encounters
  4. Fetches the exact Patient resources for those cohort patient IDs
  5. Pulls Condition resources and keeps only cohort-linked rows
  6. Flattens nested FHIR JSON into clean pandas DataFrames
  7. Saves three CSV files: patients.csv, encounters.csv, conditions.csv

Run with:
    python fhir_pipeline_linked_v2.py
"""

import asyncio
import json
import os
import time
from datetime import datetime, date
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

import pandas as pd
from fhirpy import AsyncFHIRClient

# ── CONFIG ───────────────────────────────────────────────────────────────────
FHIR_BASE_URL = "https://hapi.fhir.org/baseR4"

ENCOUNTER_LIMIT = 800
CONDITION_LIMIT = 1500
DATA_DIR = "./data"

# Fetching patients one by one is slower, but it is the correct way for this cohort.
PATIENT_FETCH_PAUSE_SECONDS = 0.05


# ── HELPERS ──────────────────────────────────────────────────────────────────
def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"  📁  Output folder: {DATA_DIR}/")


def age_from_birthdate(birth_str):
    if not birth_str:
        return None
    try:
        born = datetime.strptime(str(birth_str)[:10], "%Y-%m-%d").date()
        today = date.today()
        return (today - born).days // 365
    except Exception:
        return None


def parse_date(date_str):
    if not date_str:
        return None
    try:
        return datetime.strptime(str(date_str)[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def section(title):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def normalize_id(value):
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return text


def fetch_patient_by_id(patient_id: str):
    """
    Fetch one Patient resource directly by ID from:
        https://hapi.fhir.org/baseR4/Patient/{id}
    Returns the raw JSON dict, or None if not found / failed.
    """
    patient_id = normalize_id(patient_id)
    if not patient_id:
        return None

    url = f"{FHIR_BASE_URL}/Patient/{patient_id}"
    try:
        with urlopen(url, timeout=30) as response:
            return json.load(response)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        return None
    except Exception:
        return None


# ── RESOURCE EXTRACTORS ──────────────────────────────────────────────────────
def extract_patient(raw: dict) -> dict:
    pid = normalize_id(raw.get("id", ""))
    gender = raw.get("gender", "unknown")
    birth_str = raw.get("birthDate", None)
    age = age_from_birthdate(birth_str)

    name_list = raw.get("name", [])
    if name_list:
        family = name_list[0].get("family", "")
        given = " ".join(name_list[0].get("given", []))
        name = f"{given} {family}".strip()
    else:
        name = "Unknown"

    deceased_bool = raw.get("deceasedBoolean", False)
    deceased_date = raw.get("deceasedDateTime", None)
    is_deceased = bool(deceased_bool or deceased_date)

    return {
        "patient_id": pid,
        "name": name,
        "gender": gender,
        "birth_date": birth_str,
        "age": age,
        "is_deceased": is_deceased,
    }


def extract_encounter(raw: dict) -> dict:
    eid = normalize_id(raw.get("id", ""))
    status = raw.get("status", "unknown")

    enc_class_obj = raw.get("class", {})
    enc_class = enc_class_obj.get("code", "unknown") if isinstance(enc_class_obj, dict) else "unknown"

    period = raw.get("period", {})
    start_str = period.get("start", None)
    end_str = period.get("end", None)
    start_date = parse_date(start_str)
    end_date = parse_date(end_str)

    los_days = None
    if start_date and end_date:
        los_days = (end_date - start_date).days
        if los_days < 0:
            los_days = None

    subject_ref = raw.get("subject", {}).get("reference", "")
    patient_id = normalize_id(subject_ref.replace("Patient/", "") if subject_ref else "")

    hosp = raw.get("hospitalization", {})
    discharge_disp_obj = hosp.get("dischargeDisposition", {})
    if isinstance(discharge_disp_obj, dict):
        coding = discharge_disp_obj.get("coding", [{}])
        discharge_disp = coding[0].get("code", "unknown") if coding else "unknown"
    else:
        discharge_disp = "unknown"

    type_list = raw.get("type", [])
    enc_type = "unknown"
    if type_list:
        codings = type_list[0].get("coding", [])
        if codings:
            enc_type = codings[0].get("code", "unknown")

    return {
        "encounter_id": eid,
        "patient_id": patient_id,
        "status": status,
        "enc_class": enc_class,
        "enc_type": enc_type,
        "start_date": start_date,
        "end_date": end_date,
        "los_days": los_days,
        "discharge_disp": discharge_disp,
    }


def extract_condition(raw: dict) -> dict:
    cid = normalize_id(raw.get("id", ""))

    subject_ref = raw.get("subject", {}).get("reference", "")
    patient_id = normalize_id(subject_ref.replace("Patient/", "") if subject_ref else "")

    enc_ref = raw.get("encounter", {}).get("reference", "")
    encounter_id = normalize_id(enc_ref.replace("Encounter/", "") if enc_ref else "")

    code_obj = raw.get("code", {})
    codings = code_obj.get("coding", [])
    if codings:
        diag_code = codings[0].get("code", "unknown")
        diag_display = codings[0].get("display", "unknown")
        diag_system = codings[0].get("system", "unknown")
    else:
        diag_code = "unknown"
        diag_display = code_obj.get("text", "unknown")
        diag_system = "unknown"

    clin_status_obj = raw.get("clinicalStatus", {})
    clin_codings = clin_status_obj.get("coding", [{}])
    clin_status = clin_codings[0].get("code", "unknown") if clin_codings else "unknown"

    return {
        "condition_id": cid,
        "patient_id": patient_id,
        "encounter_id": encounter_id,
        "diag_code": diag_code,
        "diag_display": diag_display,
        "diag_system": diag_system,
        "clinical_status": clin_status,
    }


# ── MAIN PIPELINE ────────────────────────────────────────────────────────────
async def main():
    ensure_data_dir()

    client = AsyncFHIRClient(FHIR_BASE_URL)
    print(f"\n✅ Connected to: {FHIR_BASE_URL}")

    # 1) Pull encounters first
    section(f"PULLING ENCOUNTERS FIRST (limit={ENCOUNTER_LIMIT})")
    print("  Building the cohort from real encounter-linked patient IDs...")

    raw_encounters = await client.resources("Encounter").limit(ENCOUNTER_LIMIT).fetch()
    print(f"  ✅ Received {len(raw_encounters)} encounters")

    enc_rows = [extract_encounter(e.serialize()) for e in raw_encounters]
    df_encounters = pd.DataFrame(enc_rows)

    df_encounters["patient_id"] = df_encounters["patient_id"].astype(str).str.strip()
    df_encounters["encounter_id"] = df_encounters["encounter_id"].astype(str).str.strip()

    df_encounters = df_encounters[df_encounters["patient_id"] != ""].copy()
    cohort_patient_ids = sorted(df_encounters["patient_id"].unique())
    cohort_encounter_ids = set(df_encounters["encounter_id"].unique())

    print(f"  Encounters with known patient_id: {len(df_encounters)}")
    print(f"  Unique cohort patients from encounters: {len(cohort_patient_ids)}")
    print(f"  Status breakdown:\n{df_encounters['status'].value_counts().to_string()}")
    print(f"  Class breakdown:\n{df_encounters['enc_class'].value_counts().to_string()}")
    if df_encounters["los_days"].notna().any():
        print(f"  LOS (days) — mean: {df_encounters['los_days'].mean():.1f}, max: {df_encounters['los_days'].max()}")

    # 2) Fetch exact patients by ID
    section("FETCHING COHORT PATIENTS BY ID")
    print("  This is slower, but it is the correct linkage strategy...")

    patient_rows = []
    failed_patient_ids = []

    for i, patient_id in enumerate(cohort_patient_ids, start=1):
        raw_patient = await asyncio.to_thread(fetch_patient_by_id, patient_id)
        if raw_patient:
            patient_rows.append(extract_patient(raw_patient))
        else:
            failed_patient_ids.append(patient_id)

        if i % 25 == 0 or i == len(cohort_patient_ids):
            print(f"  Progress: {i}/{len(cohort_patient_ids)} patient IDs fetched")

        if PATIENT_FETCH_PAUSE_SECONDS > 0:
            await asyncio.sleep(PATIENT_FETCH_PAUSE_SECONDS)

    df_patients = pd.DataFrame(patient_rows)
    if df_patients.empty:
        df_patients = pd.DataFrame(columns=["patient_id", "name", "gender", "birth_date", "age", "is_deceased"])
    else:
        df_patients["patient_id"] = df_patients["patient_id"].astype(str).str.strip()

    print(f"  ✅ Cohort patients fetched successfully: {len(df_patients)}")
    print(f"  Failed patient fetches: {len(failed_patient_ids)}")

    if len(df_patients) > 0:
        age_non_null = df_patients["age"].dropna()
        if len(age_non_null) > 0:
            print(f"  Age range: {age_non_null.min():.0f}–{age_non_null.max():.0f} (mean {age_non_null.mean():.1f})")
        print(f"  Gender breakdown:\n{df_patients['gender'].value_counts().to_string()}")
        print(f"  Missing ages: {df_patients['age'].isna().sum()}")
    else:
        print("  ⚠️ No cohort patients could be fetched by ID.")

    # Keep only encounters whose patient we actually fetched
    matched_patient_ids = set(df_patients["patient_id"])
    df_encounters = df_encounters[df_encounters["patient_id"].isin(matched_patient_ids)].copy()

    print(f"  ✅ Encounters retained after exact patient matching: {len(df_encounters)}")

    # 3) Pull conditions and keep only cohort-linked rows
    section(f"PULLING CONDITIONS (limit={CONDITION_LIMIT})")
    print("  Keeping only conditions linked to the matched cohort...")

    raw_conditions = await client.resources("Condition").limit(CONDITION_LIMIT).fetch()
    print(f"  ✅ Received {len(raw_conditions)} conditions")

    cond_rows = [extract_condition(c.serialize()) for c in raw_conditions]
    df_conditions = pd.DataFrame(cond_rows)
    if df_conditions.empty:
        df_conditions = pd.DataFrame(columns=["condition_id", "patient_id", "encounter_id", "diag_code", "diag_display", "diag_system", "clinical_status"])
    else:
        df_conditions["patient_id"] = df_conditions["patient_id"].astype(str).str.strip()
        df_conditions["encounter_id"] = df_conditions["encounter_id"].astype(str).str.strip()

    cohort_encounter_ids = set(df_encounters["encounter_id"].unique())
    df_conditions = df_conditions[
        (df_conditions["patient_id"].isin(matched_patient_ids)) |
        (df_conditions["encounter_id"].isin(cohort_encounter_ids))
    ].copy()

    print(f"  ✅ Cohort-linked conditions retained: {len(df_conditions)}")
    if len(df_conditions) > 0:
        print(f"  Clinical status:\n{df_conditions['clinical_status'].value_counts().to_string()}")
        print("  Top 10 diagnosis codes:")
        print(df_conditions["diag_code"].value_counts().head(10).to_string())
        print(f"  Conditions linked to an encounter: {(df_conditions['encounter_id'] != '').sum()}")
    else:
        print("  ⚠️ No conditions linked to the matched cohort were found.")

    # 4) Save files
    section("SAVING LINKED CSV FILES")
    df_patients.to_csv(f"{DATA_DIR}/patients.csv", index=False)
    print(f"  💾 Saved → {DATA_DIR}/patients.csv")

    df_encounters.to_csv(f"{DATA_DIR}/encounters.csv", index=False)
    print(f"  💾 Saved → {DATA_DIR}/encounters.csv")

    df_conditions.to_csv(f"{DATA_DIR}/conditions.csv", index=False)
    print(f"  💾 Saved → {DATA_DIR}/conditions.csv")

    # 5) Summary
    section("PIPELINE COMPLETE — LINKAGE SUMMARY")
    encounter_patient_match_rate = (
        df_encounters["patient_id"].isin(matched_patient_ids).mean() * 100
        if len(df_encounters) > 0 else 0
    )

    print(f"""
  ✅ patients.csv   → {len(df_patients)} rows, {len(df_patients.columns)} columns
  ✅ encounters.csv → {len(df_encounters)} rows, {len(df_encounters.columns)} columns
  ✅ conditions.csv → {len(df_conditions)} rows, {len(df_conditions.columns)} columns

  Encounter → Patient match rate: {encounter_patient_match_rate:.1f}%

  Next step:
    1. Run python fhir_model_fixed_v2.py
    2. Check the feature matrix shape
    3. Confirm we now have real training rows
""")


if __name__ == "__main__":
    asyncio.run(main())
