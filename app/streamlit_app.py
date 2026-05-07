import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.predict import predict_dataframe, predict_single

st.set_page_config(page_title="Cancer Risk Prediction", layout="wide")

st.title("Cancer Risk Prediction System")
st.write(
    "This app predicts Low, Medium, or High cancer risk using the trained model. "
    "The leakage column Overall_Risk_Score is not used by the model."
)

mode = st.sidebar.radio("Choose prediction mode", ["Single Prediction", "Batch CSV Prediction"])

if mode == "Single Prediction":
    st.subheader("Single Patient Prediction")

    col1, col2, col3 = st.columns(3)
    with col1:
        cancer_type = st.selectbox("Cancer Type", ["Breast", "Prostate", "Skin", "Colon", "Lung"])
        age = st.number_input("Age", min_value=1, max_value=120, value=50)
        gender = st.selectbox("Gender", [0, 1], help="Use the same coding as the dataset")
        smoking = st.slider("Smoking", 0, 10, 5)
        alcohol_use = st.slider("Alcohol Use", 0, 10, 5)
        obesity = st.slider("Obesity", 0, 10, 5)
    with col2:
        family_history = st.selectbox("Family History", [0, 1])
        diet_red_meat = st.slider("Diet Red Meat", 0, 10, 5)
        diet_salted_processed = st.slider("Diet Salted/Processed", 0, 10, 5)
        fruit_veg_intake = st.slider("Fruit/Veg Intake", 0, 10, 5)
        physical_activity = st.slider("Physical Activity", 0, 10, 5)
        air_pollution = st.slider("Air Pollution", 0, 10, 5)
    with col3:
        occupational_hazards = st.slider("Occupational Hazards", 0, 10, 5)
        brca_mutation = st.selectbox("BRCA Mutation", [0, 1])
        h_pylori = st.selectbox("H. Pylori Infection", [0, 1])
        calcium_intake = st.slider("Calcium Intake", 0, 10, 5)
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
        physical_activity_level = st.slider("Physical Activity Level", 0, 10, 5)

    input_data = {
        "Cancer_Type": cancer_type,
        "Age": age,
        "Gender": gender,
        "Smoking": smoking,
        "Alcohol_Use": alcohol_use,
        "Obesity": obesity,
        "Family_History": family_history,
        "Diet_Red_Meat": diet_red_meat,
        "Diet_Salted_Processed": diet_salted_processed,
        "Fruit_Veg_Intake": fruit_veg_intake,
        "Physical_Activity": physical_activity,
        "Air_Pollution": air_pollution,
        "Occupational_Hazards": occupational_hazards,
        "BRCA_Mutation": brca_mutation,
        "H_Pylori_Infection": h_pylori,
        "Calcium_Intake": calcium_intake,
        "BMI": bmi,
        "Physical_Activity_Level": physical_activity_level,
    }

    if st.button("Predict Risk"):
        result = predict_single(input_data)
        st.success(f"Predicted Risk Level: {result['Predicted_Risk_Level']}")
        proba_cols = [col for col in result if col.startswith("Probability_")]
        st.dataframe(pd.DataFrame([{col: result[col] for col in proba_cols}]))

else:
    st.subheader("Batch CSV Prediction")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Uploaded data preview:")
        st.dataframe(df.head())

        if st.button("Run Batch Prediction"):
            predictions = predict_dataframe(df)
            st.write("Prediction results:")
            st.dataframe(predictions.head())
            csv = predictions.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv,
                file_name="cancer_risk_predictions.csv",
                mime="text/csv",
            )
