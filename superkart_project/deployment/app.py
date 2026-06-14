import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib

# Download and load the model
model_path = hf_hub_download(repo_id="whuuno/superkart", filename="best_superkart_sales_prediction_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI for Superkart Prediction
st.title("Superkart Sales Prediction App")
st.write("This tool predicts the sales of a Superkart based on the product and store details.")

# User input
st.subheader("Enter the product details:")
product_weight = st.number_input("Product Weight", min_value=0.0, max_value=100.0, step=1.0, value=90.0)
product_sugar_content = st.selectbox("Product Sugar Content", ['Low Sugar', 'Regular', 'No Sugar', 'reg'])
product_allocated_area = st.number_input("Product Allocated Area", min_value=0.0, step=0.001, value=0.027)
product_type = st.selectbox("Product Type", ['Frozen Foods', 'Dairy', 'Canned', 'Baking Goods',
           'Health and Hygiene', 'Snack Foods', 'Meat', 'Household',
           'Hard Drinks', 'Fruits and Vegetables', 'Breads', 'Soft Drinks',
           'Breakfast', 'Others', 'Starchy Foods', 'Seafood'])
product_MRP = st.number_input("Product MRP", min_value=0.0, step=0.5, value=117.08)
store_id = st.selectbox("Store Id", ['OUT004', 'OUT003', 'OUT001', 'OUT002'])
store_establishment_year = st.number_input("Store Establishment Year", min_value=1900, max_value=2100, step=1, value=2009)
store_size = st.selectbox("Store Size", ['Medium', 'High', 'Small'])
store_location_city_type = st.selectbox("Store Location City Type", ['Tier 2', 'Tier 1', 'Tier 3'])
store_type = st.selectbox("Store Type", ['Supermarket Type2', 'Departmental Store', 'Supermarket Type1', 'Food Mart'])


# Assemble input into DataFrame
input_data = pd.DataFrame([{
         "product_weight":           product_weight,
         "product_sugar_content":    product_sugar_content,
         "product_allocated_area":   product_allocated_area,
         "product_type":             product_type,
         "product_MRP":              product_MRP,
         "store_id":                 store_id,
         "store_establishment_year": store_establishment_year,
         "store_size":               store_size,
         "store_location_city_type": store_location_city_type,
         "store_type":               store_type
    }])


if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    st.write(f"The predicted sale of the Superkart is {prediction}.")
