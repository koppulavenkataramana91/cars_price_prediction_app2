import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load saved model and data as described above
df = pickle.load(open('cars_df.pkl', 'rb'))  # Your original DataFrame
pipe = pickle.load(open('cars_pipe.pkl', 'rb'))  # Your trained pipeline

st.title("Car Price Predictor App")

# Inputs from user for prediction
car_name = st.selectbox("Car Name", df['name'].unique())
fuel_type = st.selectbox("Fuel Type", df['fuel'].unique())
year = st.slider("Year", int(df['year'].min()), int(df['year'].max()), int(df['year'].median()))
transmission = st.selectbox("transmission", df['transmission'].unique())
owner = st.selectbox("Owner", df['owner'].unique())
seller_type = st.selectbox("Seller Type", df['seller_type'].unique())
kilometer= st.number_input("Kilometer Driven", min_value=0, max_value=int(df['km_driven'].max()), value=10000, step=1000)

if st.button("PREDICT PRICE"):
    # Build input as DataFrame (correct format!)
    input_df = pd.DataFrame([{
        'name': car_name,
        'fuel': fuel_type,
        'year': year,
        'transmission': transmission,
        'owner': owner,
        'seller_type': seller_type,
        'km_driven': kilometer,
    }])

    # Predict
    try:
        price_pred = pipe.predict(input_df)
        final_price = int(round(price_pred[0], -3))  # Rounded to nearest 1000
        st.subheader(f"Estimated Price of car with above requirements is: ₹{final_price}")
    except Exception as e:
        st.error(f"Prediction failed. Details: {e}")
