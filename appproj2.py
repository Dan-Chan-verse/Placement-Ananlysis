import streamlit as st
import numpy as np
import pickle

# Load both your model and scaler assets
@st.cache_resource
def load_assets():
    with open('model.pkl', 'rb') as f_model:
        model = pickle.load(f_model)
    with open('scaler.pkl', 'rb') as f_scaler:
        scaler = pickle.load(f_scaler)
    return model, scaler

try:
    model, scaler = load_assets()
except FileNotFoundError:
    st.error("Error: Please make sure both 'model.pkl' and 'scaler.pkl' are exported into this folder.")
    st.stop()

# Title and App Layout
st.title("🎓 College Performance & Placement Predictor")
st.write("Adjust your metrics to check your placement status prediction!")
st.markdown("---")

# Input Sliders
cgpa = st.slider("Select your CGPA:", min_value=0.0, max_value=10.0, value=7.0, step=0.1)
iq = st.slider("Select your IQ Level:", min_value=70, max_value=160, value=100, step=1)

st.markdown("---")

if st.button("Predict Placement Status", type="primary"):
    # 1. Structure the raw data into a 2D format [[cgpa, iq]]
    raw_data = np.array([[cgpa, iq]])
    
    # 2. Scale the data using the exact scaler from your notebook pipeline
    scaled_data = scaler.transform(raw_data)
    
    # 3. Pass the correctly scaled input matrix into your model
    prediction = model.predict(scaled_data)[0]
    
    # Output logic responses
    if prediction == 1:
        st.balloons()
        st.success("🎉 Congrats! You will secure a placement!")
    else:
        st.error("📉 Aur mehnat kro, aise nhi hoga!")