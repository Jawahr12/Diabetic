
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Hospital Readmission Predictor",
    page_icon="🏥",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "readmission_model.pkl"
    return joblib.load(model_path)

model = load_model()

# Application title
st.title("🏥 Diabetic Patient Readmission Predictor")

st.write(
    "Predict the likelihood of a diabetic patient "
    "being readmitted to hospital within 30 days."
)

st.sidebar.header("About the Model")
st.sidebar.write("Model: Gradient Boosting")
st.sidebar.write("Task: Binary Classification")
st.sidebar.write("Input Features: 35")
st.sidebar.write("Dataset: Diabetes 130-US Hospitals")

st.divider()

with st.form("patient_form"):

    # SECTION 1
    st.header("1. Patient and Admission Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.selectbox(
            "Age Group",
            options=list(range(5, 100, 10)),
            format_func=lambda x: f"{x-5}–{x+5} years",
            index=6
        )

        gender = st.selectbox(
            "Gender", ["Female", "Male"]
        )

        race = st.selectbox(
            "Race",
            ["Caucasian", "Unknown", "AfricanAmerican",
             "Other", "Asian", "Hispanic"]
        )

    with col2:
        admission_type = st.selectbox(
            "Admission Type ID",
            ["1", "2", "3", "Unknown", "7", "4"]
        )

        discharge = st.selectbox(
            "Discharge Disposition ID",
            ["3", "6", "1", "22", "2", "Unknown",
             "8", "4", "7", "5", "23", "17", "9",
             "24", "28", "10", "15", "16", "12", "27"]
        )

        admission_source = st.selectbox(
            "Admission Source ID",
            ["7", "1", "4", "Unknown", "5", "6",
             "3", "2", "22", "10", "25", "8",
             "11", "14", "13"]
        )

    with col3:
        specialty = st.selectbox(
            "Medical Specialty",
            ["InternalMedicine",
             "Orthopedics-Reconstructive",
             "Surgery-General", "Unknown",
             "Orthopedics", "Cardiology",
             "Emergency/Trauma", "Other",
             "Radiologist", "Nephrology",
             "Family/GeneralPractice"]
        )

    st.divider()

    # SECTION 2
    st.header("2. Hospital Stay and Previous Visits")

    col1, col2, col3 = st.columns(3)

    with col1:
        time_in_hospital = st.number_input(
            "Days in Hospital", 1, 14, 4
        )

        num_lab_procedures = st.number_input(
            "Number of Lab Procedures", 1, 132, 44
        )

        num_procedures = st.number_input(
            "Number of Procedures", 0, 6, 1
        )

    with col2:
        num_medications = st.number_input(
            "Number of Medications", 1, 79, 14
        )

        number_diagnoses = st.number_input(
            "Number of Diagnoses", 1, 16, 8
        )

        number_outpatient = st.number_input(
            "Previous Outpatient Visits", 0, 42, 0
        )

    with col3:
        number_emergency = st.number_input(
            "Previous Emergency Visits", 0, 42, 0
        )

        number_inpatient = st.number_input(
            "Previous Inpatient Visits", 0, 12, 0
        )

    st.divider()

    # SECTION 3
    st.header("3. Diagnosis and Laboratory Results")

    diagnosis_options = [
        "Circulatory", "Diabetes", "Respiratory",
        "Digestive", "Musculoskeletal", "Injury",
        "Genitourinary", "Neoplasms", "Other"
    ]

    col1, col2, col3 = st.columns(3)

    with col1:
        diag_1 = st.selectbox(
            "Primary Diagnosis", diagnosis_options
        )

        max_glu_serum = st.selectbox(
            "Glucose Serum Result",
            ["Not tested", ">200", "Norm", ">300"]
        )

    with col2:
        diag_2 = st.selectbox(
            "Secondary Diagnosis",
            ["None"] + diagnosis_options
        )

        A1Cresult = st.selectbox(
            "HbA1c Result",
            ["Not tested", ">8", ">7", "Norm"]
        )

    with col3:
        diag_3 = st.selectbox(
            "Additional Diagnosis",
            ["None"] + diagnosis_options
        )

    st.divider()

    # SECTION 4
    st.header("4. Diabetes Medications")

    medication_names = [
        "metformin", "repaglinide", "nateglinide",
        "glimepiride", "glipizide", "glyburide",
        "pioglitazone", "rosiglitazone", "acarbose",
        "insulin", "glyburide-metformin"
    ]

    medication_values = {}
    columns = st.columns(3)

    for i, medication in enumerate(medication_names):

        options = ["No", "Steady", "Up", "Down"]

        if medication == "acarbose":
            options = ["No", "Steady", "Up"]

        with columns[i % 3]:
            medication_values[medication] = st.selectbox(
                medication.capitalize(),
                options
            )

    col1, col2 = st.columns(2)

    with col1:
        change = st.selectbox(
            "Medication Changed?",
            ["No", "Ch"],
            format_func=lambda x: "Yes" if x == "Ch" else "No"
        )

    with col2:
        diabetesMed = st.selectbox(
            "Diabetes Medication Prescribed?",
            ["Yes", "No"]
        )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Readmission Risk",
        type="primary",
        use_container_width=True
    )

# Make prediction
if submitted:

    # Automatically calculate engineered features
    total_prior_visits = (
        number_outpatient
        + number_emergency
        + number_inpatient
    )

    medications_per_day = (
        num_medications / time_in_hospital
    )

    # Create patient input dictionary
    patient_data = {
        "race": race,
        "gender": gender,
        "admission_type_id": admission_type,
        "discharge_disposition_id": discharge,
        "admission_source_id": admission_source,
        "time_in_hospital": time_in_hospital,
        "medical_specialty": specialty,
        "num_lab_procedures": num_lab_procedures,
        "num_procedures": num_procedures,
        "num_medications": num_medications,
        "number_outpatient": number_outpatient,
        "number_emergency": number_emergency,
        "number_inpatient": number_inpatient,
        "number_diagnoses": number_diagnoses,
        "max_glu_serum": max_glu_serum,
        "A1Cresult": A1Cresult,
        **medication_values,
        "change": change,
        "diabetesMed": diabetesMed,
        "age_mid": age,
        "diag_1_group": diag_1,
        "diag_2_group": diag_2,
        "diag_3_group": diag_3,
        "total_prior_visits": total_prior_visits,
        "medications_per_day": medications_per_day
    }

    # Convert inputs into a DataFrame
    input_df = pd.DataFrame([patient_data])

    # Match the trained model's feature order
    input_df = input_df[list(model.feature_names_in_)]

    # Generate prediction and probability
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    # Display results
    st.header("5. Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Estimated Readmission Probability",
            f"{probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Model Prediction",
            "Readmitted" if prediction == 1
            else "Not Readmitted"
        )

    st.progress(float(probability))

    if prediction == 1:
        st.warning(
            "The model predicts readmission within 30 days. "
            "This case may warrant further review."
        )
    else:
        st.success(
            "The model predicts no readmission within 30 days. "
            "This does not rule out readmission."
        )

    with st.expander("View Engineered Features"):
        st.write("Total Previous Visits:", total_prior_visits)
        st.write(
            "Medications per Day:",
            round(medications_per_day, 2)
        )

    with st.expander("View Patient Input Data"):
        st.dataframe(input_df)

st.divider()

st.caption(
    "Academic data science project. "
    "Not validated for clinical decision-making."
)
