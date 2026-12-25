import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Robust Regression Engine", layout="centered")
st.title("Robust Regression Engine — House Price Predictor")
st.write("Predict **house_price_inr** using the best-performing model (`SVR (RBF Tuned)`).")

@st.cache_resource
def load_model():
    return joblib.load("best_regression_model.joblib")

model = load_model()

col1, col2 = st.columns(2)
with col1:
    area_sqft = st.number_input("Area (sqft)", min_value=300, max_value=10000, value=1800, step=50)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
    location_score = st.slider("Location Score", min_value=1.0, max_value=10.0, value=7.0, step=0.1)
    property_age = st.number_input("Property Age (years)", min_value=0, max_value=120, value=10)
    distance_city_km = st.number_input("Distance to City (km)", min_value=0.0, max_value=100.0, value=8.0, step=0.5)

with col2:
    near_school = st.selectbox("Near School", options=[0, 1], index=1)
    near_metro = st.selectbox("Near Metro", options=[0, 1], index=1)
    crime_rate_index = st.slider("Crime Rate Index", min_value=0.0, max_value=15.0, value=3.5, step=0.1)
    sale_year = st.number_input("Sale Year", min_value=2010, max_value=2030, value=2024)
    sale_month = st.slider("Sale Month", min_value=1, max_value=12, value=6)

if st.button("Predict House Price"):
    input_df = pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "location_score": location_score,
        "property_age": property_age,
        "distance_city_km": distance_city_km,
        "near_school": near_school,
        "near_metro": near_metro,
        "crime_rate_index": crime_rate_index,
        "sale_year": sale_year,
        "sale_month": sale_month,
    }])
    pred_inr = float(model.predict(input_df)[0])
    st.success(f"Estimated Price: ₹ {pred_inr:,.0f}")
