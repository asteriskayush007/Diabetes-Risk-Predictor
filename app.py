import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("rf_model.pkl", "rb"))

# Set page config
st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")

# Title and description
st.title("🩺 Diabetes Risk Predictor")
st.markdown("""
This app uses machine learning to predict whether a person is at risk of **diabetes** based on medical inputs.
Please fill in the details below:
""")

st.markdown("---")

# Two-column layout
col1, col2 = st.columns(2)

with col1:
    preg = st.number_input("👶 Pregnancies", min_value=0, step=1)
    glucose = st.number_input("🧪 Glucose Level", min_value=0)
    bp = st.number_input("💉 Blood Pressure", min_value=0)
    skin = st.number_input("🧬 Skin Thickness", min_value=0)

with col2:
    insulin = st.number_input("🧫 Insulin", min_value=0)
    bmi = st.number_input("⚖️ BMI", min_value=0.0, format="%.2f")
    dpf = st.number_input("🧬 Diabetes Pedigree Function", min_value=0.0, format="%.3f")
    age = st.number_input("🎂 Age", min_value=0)

st.markdown("---")

# Prediction button
if st.button("🔍 Predict Diabetes Risk"):
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    result = model.predict(input_data)

    if result[0] == 1:
        st.error("⚠️ **High Risk of Diabetes** detected!")
    else:
        st.success("✅ **Low Risk of Diabetes** detected!")

    st.markdown("---")
    st.markdown("**Note**: This is a prototype and not a medical diagnosis.")
