"""
config.py
=========
Central configuration for the cardiovascular risk prediction pipeline.

Holds filesystem paths, the global random seed, NHANES variable-name
mappings, and split ratios in one place so every module (and every
notebook) stays in sync. Editing behaviour for the whole pipeline should
only ever require editing this file.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- 
# Reproducibility
# --------------------------------------------------------------------------- 
RANDOM_SEED: int = 42

# --------------------------------------------------------------------------- 
# Filesystem layout
# --------------------------------------------------------------------------- 
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

for _dir in (RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, MODELS_DIR, DOCS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- 
# NHANES 2021-2023 ("_L" cycle) source files and merge key
# --------------------------------------------------------------------------- 
SEQN: str = "SEQN"

NHANES_FILES: dict[str, str] = {
    "DEMO": "DEMO_L.xpt",      # Demographics
    "BMX": "BMX_L.xpt",        # Body measures (BMI, waist, height, weight)
    "BPXO": "BPXO_L.xpt",      # Oscillometric blood pressure
    "SMQ": "SMQ_L.xpt",        # Smoking - cigarette use
    "DIQ": "DIQ_L.xpt",        # Diabetes
    "BPQ": "BPQ_L.xpt",        # Blood pressure & cholesterol questionnaire
    "PAQ": "PAQ_L.xpt",        # Physical activity
    "TCHOL": "TCHOL_L.xpt",    # Total cholesterol
    "HDL": "HDL_L.xpt",        # HDL cholesterol
    "TRIGLY": "TRIGLY_L.xpt",  # Triglycerides & LDL (fasting subsample)
    "GHB": "GHB_L.xpt",        # Glycohemoglobin (HbA1c)
    "GLU": "GLU_L.xpt",        # Fasting plasma glucose (fasting subsample)
    "HSCRP": "HSCRP_L.xpt",    # High-sensitivity C-reactive protein
    "INS": "INS_L.xpt",        # Insulin (fasting subsample)
    "MCQ": "MCQ_L.xpt",        # Medical conditions (outcome variables live here)
}

# --------------------------------------------------------------------------- 
# Outcome (target) definition
# --------------------------------------------------------------------------- 
# NHANES self-reported "has a doctor ever told you that you had ... ?"
# 1 = Yes, 2 = No, 7 = Refused, 9 = Don't know, NaN = not asked (skip pattern)
CVD_SOURCE_VARS: dict[str, str] = {
    "MCQ160B": "congestive_heart_failure",
    "MCQ160C": "coronary_heart_disease",
    "MCQ160E": "heart_attack",
}
NHANES_YES: int = 1
NHANES_NO: int = 2
NHANES_MISSING_CODES: tuple[int, ...] = (7, 9)  # Refused / Don't know -> NaN

# --------------------------------------------------------------------------- 
# Raw NHANES variable -> readable feature name map
# --------------------------------------------------------------------------- 
RAW_TO_READABLE: dict[str, str] = {
    # Demographics
    "RIDAGEYR": "age",
    "RIAGENDR": "sex",          # 1 = Male, 2 = Female
    "RIDRETH3": "race_ethnicity",
    # Anthropometric
    "BMXBMI": "bmi",
    "BMXWAIST": "waist_circumference",
    "BMXWT": "weight_kg",
    "BMXHT": "height_cm",
    # Blood pressure (oscillometric, average of up to 3 readings computed downstream)
    "BPXOSY1": "sbp_1",
    "BPXOSY2": "sbp_2",
    "BPXOSY3": "sbp_3",
    "BPXODI1": "dbp_1",
    "BPXODI2": "dbp_2",
    "BPXODI3": "dbp_3",
    # Smoking
    "SMQ020": "smoked_100_cigarettes",  # 1 = Yes, 2 = No
    "SMQ040": "smokes_now",             # 1 = Every day, 2 = Some days, 3 = Not at all
    # Physical activity
    "PAD680": "sedentary_minutes_per_day",
    # Diabetes
    "DIQ010": "diabetes_dx",            # 1 = Yes, 2 = No, 3 = Borderline
    # Hypertension / cholesterol questionnaire
    "BPQ020": "hypertension_dx",        # 1 = Yes, 2 = No
    "BPQ080": "high_cholesterol_dx",    # 1 = Yes, 2 = No
    # Lipids
    "LBXTC": "total_cholesterol",
    "LBDHDD": "hdl_cholesterol",
    "LBDLDL": "ldl_cholesterol",
    "LBXTLG": "triglycerides",
    # Glycemic
    "LBXGH": "hba1c",
    "LBXGLU": "fasting_glucose",
    "LBXIN": "insulin",
    # Inflammation
    "LBXHSCRP": "hscrp",
}

# --------------------------------------------------------------------------- 
# Train / validation / test split
# --------------------------------------------------------------------------- 
TRAIN_SIZE: float = 0.70
VAL_SIZE: float = 0.15
TEST_SIZE: float = 0.15
assert abs(TRAIN_SIZE + VAL_SIZE + TEST_SIZE - 1.0) < 1e-9

TARGET_COL: str = "cvd"
