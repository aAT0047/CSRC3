"""SOMIP preoperative clinical feature definitions and published single-label risk score subsets."""
import pandas as pd

LABEL_NAMES = ["SL", "SSI", "Sepsis", "ODF", "Mortality"]

# 35 core clinical predictors ranked by preoperative SHAP importance (Sections 4.1, 4.3, 4.5–4.6)
CLINICAL_35_SPECS = [
    ("Ventilator_Dependent", "Ventilator_Dependent_Within_48_H", "cat"),
    ("Base_Excess", "Base_ind", "cat"),
    ("Serum_Albumin", "alb_ind", "cat"),
    ("Serum_Urea", "urea_ind", "cat"),
    ("Age", "age_cat", "cat"),
    ("pH", "PH_IND", "cat"),
    ("Pulse_Rate", "pulse_ind", "cat"),
    ("Septic_Shock", "Presence_Of_Septic_Shock_Before", "cat"),
    ("Functional_Status", "Functional_Health_Status__Pre_Op", "cat"),
    ("Hypertension_Drugs", "Hypertensive_Drugs__Pre_Op1_", "cat"),
    ("Ascites", "Presence_Of_Ascites_Within_30_Da", "cat"),
    ("Emergency_Urgency", "degree_of_Emergency", "cat"),
    ("INR", "INR_ind", "cat"),
    ("Systolic_BP", "SBP_ind", "cat"),
    ("Sex", "Sex", "cat"),
    ("Disseminated_Cancer", "Presence_Of_Disseminated_Cancer", "cat"),
    ("ASA_Status", "ASA_Status__Pre_Op2_", "cat"),
    ("Serum_Creatinine", "creat_ind", "cat"),
    ("Max_Complexity_Score", "Max_Complexity_Score__P__Px__Ot", "num"),
    ("WBC_Count", "WBC_ind", "cat"),
    ("Hemoglobin", "HAEM_ind", "cat"),
    ("Alkaline_Phosphatase", "Alk_ind", "cat"),
    ("Platelet_Count", "PLAT_ind", "cat"),
    ("pCO2", "PCO2_ind", "cat"),
    ("Total_Bilirubin", "Bili_ind", "cat"),
    ("Serum_ALT", "ALT_ind", "cat"),
    ("Serum_Sodium", "sodium_ind", "cat"),
    ("Serum_Potassium", "pot_ind", "cat"),
    ("Current_Smoker", "Current_Smoker_Within_One_Year__", "cat"),
    ("Diabetes", "Diabetes_Mellitus__Pre_Op1_", "cat"),
    ("Severe_COPD", "Severe_COPD__Pre_Op1_", "cat"),
    ("Recent_MI", "Myocardial_Infarction_Within_Pas", "cat"),
    ("Alcohol", "Alcohol____2_Units_Per_Day_In_Th", "cat"),
    ("Angina", "Angina_Within_30_Days_Prior_To_S", "cat"),
    ("CHF", "CHF_Within_30_Days_Prior_To_Surg", "cat"),
]

# Additional preoperative clinical indicators used by published risk calculators (Table 2)
EXTRA_SPECS = [
    ("CVA_Stroke", "CVA_Stroke__Pre_Op1_", "cat"),
    ("TIA", "TIA__Pre_Op1_", "cat"),
    ("Cardiac_Surgery", "Cardiac_Surgery__Pre_Op1_", "cat"),
    ("PTCA", "PTCA__Pre_Op1_", "cat"),
    ("Renal_Failure", "Acute_Or_Chronic_Renal_Failure_R", "cat"),
    ("Acute_Renal", "Presence_Of_Acute_Renal_Failure", "cat"),
    ("Dyspnea", "Dyspnea_Prior_To_Surgery__Pre_Op", "cat"),
    ("Neurological", "Neurological_Status__Pre_Op2_", "cat"),
    ("Preop_Sepsis", "Presence_Of_Sepsis_Within_48_Hou", "cat"),
    ("Steroid", "Oral_or_Parenteral_Steroid_Use__", "cat"),
    ("Bleeding", "Presence_Of_Uncorrected_Bleeding", "cat"),
    ("Magnitude", "Magnitude_revised", "cat"),
    ("Haematocrit", "HAEMAT_ind", "cat"),
    ("Hemiplegia", "Hemiplegia___Hemiparesis__Pre_Op", "cat"),
    ("Hepatomegaly", "Presence_Of_Hepatomegaly__Pre_Op", "cat"),
    ("Revasc", "Revascularization_Amputation_For", "cat"),
    ("Immunosupp", "Immunosuppressant__Pre_Op1_", "cat"),
]

SINGLE_LABEL_SCORES = {
    "RCRI": ["Angina", "Recent_MI", "CHF", "CVA_Stroke", "TIA", "Diabetes", "Serum_Creatinine", "Magnitude"],
    "NSQIP": [
        "Age", "Sex", "Functional_Status", "Emergency_Urgency", "ASA_Status", "Steroid", "Ascites",
        "Preop_Sepsis", "Septic_Shock", "Ventilator_Dependent", "Disseminated_Cancer", "Diabetes",
        "Hypertension_Drugs", "CHF", "Dyspnea", "Current_Smoker", "Severe_COPD", "Renal_Failure",
        "Acute_Renal", "Bleeding", "Max_Complexity_Score",
    ],
    "CCI": [
        "Age", "Recent_MI", "CHF", "Revasc", "CVA_Stroke", "Severe_COPD", "Diabetes", "Hemiplegia",
        "Renal_Failure", "Disseminated_Cancer", "Hepatomegaly", "Ascites",
    ],
    "SURPAS": [
        "Age", "ASA_Status", "Functional_Status", "Emergency_Urgency", "Max_Complexity_Score",
        "Magnitude", "Sex", "Preop_Sepsis",
    ],
    "NELA": [
        "Age", "ASA_Status", "Dyspnea", "Angina", "CHF", "Systolic_BP", "Pulse_Rate", "Hemoglobin",
        "WBC_Count", "Serum_Urea", "Serum_Sodium", "Serum_Potassium", "Neurological",
        "Disseminated_Cancer", "Preop_Sepsis", "Emergency_Urgency", "Magnitude",
    ],
    "POSSUM": [
        "Age", "CHF", "Angina", "Severe_COPD", "Dyspnea", "Systolic_BP", "Pulse_Rate", "Neurological",
        "Hemoglobin", "WBC_Count", "Serum_Urea", "Serum_Sodium", "Serum_Potassium", "Magnitude",
        "Max_Complexity_Score", "Emergency_Urgency", "Disseminated_Cancer",
    ],
    "ASA": ["ASA_Status", "Emergency_Urgency"],
    "EuroSCORE": [
        "Age", "Sex", "Severe_COPD", "Revasc", "Neurological", "Serum_Creatinine", "Cardiac_Surgery",
        "Recent_MI", "CHF", "Angina", "Emergency_Urgency", "Ventilator_Dependent", "Septic_Shock",
    ],
    "APACHE II": [
        "Age", "Systolic_BP", "Pulse_Rate", "pH", "Serum_Sodium", "Serum_Potassium",
        "Serum_Creatinine", "Haematocrit", "WBC_Count", "Neurological", "Severe_COPD",
        "CHF", "Renal_Failure", "Ascites", "Immunosupp", "Ventilator_Dependent",
    ],
    "Mehta Score": [
        "Age", "ASA_Status", "Functional_Status", "Emergency_Urgency", "Serum_Albumin",
        "Serum_Creatinine", "Haematocrit", "WBC_Count", "Max_Complexity_Score",
        "Preop_Sepsis", "Severe_COPD", "Disseminated_Cancer",
    ],
}


def build_clinical_feature_blocks(df_raw):
    """One-hot encode preoperative SOMIP predictors with missing values preserved as a distinct category."""
    feature_blocks = {}
    for fname, raw_col, ftype in CLINICAL_35_SPECS + EXTRA_SPECS:
        if ftype == "cat":
            s = df_raw[raw_col].fillna("Missing").astype(str).str.strip()
            s = s.replace({"Ye": "Yes", "Unknown": "Missing", "N/A": "Missing", "": "Missing"})
            feature_blocks[fname] = pd.get_dummies(s, prefix=fname, dtype=float)
        else:
            vals = pd.to_numeric(df_raw[raw_col], errors="coerce")
            vals = vals.fillna(vals.median())
            feature_blocks[fname] = pd.DataFrame({fname: vals.values})
    return feature_blocks
