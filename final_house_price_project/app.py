import streamlit as st
import pandas as pd
import joblib

# Page config
st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# Title
st.title("🏠 House Price Prediction System")
st.write("Enter house details below to predict the price.")

# Layout
col1, col2 = st.columns(2)

with col1:
    gr_liv_area = st.number_input("Above Ground Living Area (sq ft)", 300, 10000, 1800)
    bedrooms = st.number_input("Bedrooms Above Ground", 1, 10, 3)
    full_bath = st.number_input("Full Bathrooms", 0, 6, 2)
    half_bath = st.number_input("Half Bathrooms", 0, 4, 1)
    garage_cars = st.number_input("Garage Capacity", 0, 6, 2)

with col2:
    total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", 0, 5000, 900)
    year_built = st.number_input("Year Built", 1800, 2026, 2005)
    overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 7)
    overall_cond = st.slider("Overall Condition (1-10)", 1, 10, 6)
    lot_area = st.number_input("Lot Area (sq ft)", 500, 50000, 8000)

# Prediction button
if st.button("Predict Price"):

    input_df = pd.DataFrame([{
        "GrLivArea": gr_liv_area,
        "BedroomAbvGr": bedrooms,
        "FullBath": full_bath,
        "HalfBath": half_bath,
        "GarageCars": garage_cars,
        "TotalBsmtSF": total_bsmt_sf,
        "YearBuilt": year_built,
        "OverallQual": overall_qual,
        "OverallCond": overall_cond,
        "LotArea": lot_area
    }])

    prediction = model.predict(input_df)[0]

    # Output
    st.success(f"💰 Estimated House Price: ${prediction:,.0f}")

    st.info("""
📊 This prediction is based on:
- Area, Bedrooms, Bathrooms
- House Quality & Condition
- Garage & Basement
- Historical housing data
""")

    st.dataframe(input_df, width="stretch", hide_index=True)

# Footer
st.markdown("---")
st.markdown("### 🚀 Built by Aniruddha Pathak")