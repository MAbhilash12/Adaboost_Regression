import streamlit as st
import pandas as pd
import joblib

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AdaBoost Regressor App",
    page_icon="📈",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load("models/adaboost_regressor.pkl")

# ==========================================
# TITLE
# ==========================================

st.title("🏠 AdaBoost Regressor - House Price Prediction")

st.write(
    "Predict California Housing Prices using AdaBoost Regressor"
)

# ==========================================
# SIDEBAR INPUTS
# ==========================================

st.sidebar.header("Enter House Features")

MedInc = st.sidebar.slider(
    "Median Income",
    0.0,
    20.0,
    5.0,
    key="medinc"
)

HouseAge = st.sidebar.slider(
    "House Age",
    1.0,
    60.0,
    20.0,
    key="houseage"
)

AveRooms = st.sidebar.slider(
    "Average Rooms",
    1.0,
    15.0,
    5.0,
    key="averooms"
)

AveBedrms = st.sidebar.slider(
    "Average Bedrooms",
    0.5,
    5.0,
    1.0,
    key="avebedrms"
)

Population = st.sidebar.slider(
    "Population",
    1.0,
    40000.0,
    1000.0,
    key="population"
)

AveOccup = st.sidebar.slider(
    "Average Occupancy",
    1.0,
    10.0,
    3.0,
    key="aveoccup"
)

Latitude = st.sidebar.slider(
    "Latitude",
    32.0,
    42.0,
    37.0,
    key="latitude"
)

Longitude = st.sidebar.slider(
    "Longitude",
    -125.0,
    -114.0,
    -120.0,
    key="longitude"
)

# ==========================================
# DATAFRAME
# ==========================================

input_data = pd.DataFrame({
    "MedInc": [MedInc],
    "HouseAge": [HouseAge],
    "AveRooms": [AveRooms],
    "AveBedrms": [AveBedrms],
    "Population": [Population],
    "AveOccup": [AveOccup],
    "Latitude": [Latitude],
    "Longitude": [Longitude]
})

# ==========================================
# SHOW INPUT
# ==========================================

st.subheader("Input Features")

st.dataframe(input_data)

# ==========================================
# PREDICTION
# ==========================================

prediction = model.predict(input_data)

st.subheader("Predicted House Price")

st.success(
    f"Estimated House Value: ${prediction[0] * 100000:,.2f}"
)

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")
st.markdown("Built with Streamlit + AdaBoost Regressor")