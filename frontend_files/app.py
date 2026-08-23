import os

import pandas as pd
import requests
import streamlit as st

# Backend API base URL:
# - On Hugging Face Spaces, set a Space variable BACKEND_URL = https://<your-username>-superkart-backend.hf.space
# - On a Codespace Docker network, pass -e BACKEND_URL=http://superkart-backend:7860
BACKEND_URL = os.environ.get("BACKEND_URL", "https://<your-username>-superkart-backend.hf.space").rstrip("/")

# Streamlit UI for SuperKart sales forecasting
st.title("SuperKart Sales Forecasting App")
st.write(
    "This app predicts the total sales revenue (`Product_Store_Sales_Total`) of a product "
    "in a particular SuperKart store, using a tuned Random Forest model served by a Flask API."
)
st.write("Provide the product and store details below and click **Predict Sales**.")

# ---------------- Product details ----------------
st.header("Product Details")
Product_Weight = st.slider("Product Weight", 4.0, 22.0, 12.66, 0.01)
Product_Sugar_Content = st.selectbox("Product Sugar Content", ["Low Sugar", "Regular", "No Sugar"])
Product_Allocated_Area = st.slider("Product Allocated Area (ratio of display area)", 0.004, 0.298, 0.027, 0.001)
Product_MRP = st.slider("Product MRP", 31.0, 266.0, 117.08, 0.01)
Product_Id_char = st.selectbox("Product Category (from Product ID)", ["FD (Food)", "DR (Drinks)", "NC (Non-Consumable)"])
Product_Type_Category = st.selectbox("Product Type Category", ["Perishables", "Non Perishables"])

# ---------------- Store details ----------------
st.header("Store Details")
Store_Size = st.selectbox("Store Size", ["Small", "Medium", "High"])
Store_Location_City_Type = st.selectbox("Store Location City Type", ["Tier 1", "Tier 2", "Tier 3"])
Store_Type = st.selectbox(
    "Store Type", ["Supermarket Type1", "Supermarket Type2", "Departmental Store", "Food Mart"]
)
Store_Age_Years = st.slider("Store Age (Years)", 1, 50, 17, 1)

# Assemble the input payload expected by the backend API
input_data = {
    "Product_Weight": Product_Weight,
    "Product_Sugar_Content": Product_Sugar_Content,
    "Product_Allocated_Area": Product_Allocated_Area,
    "Product_MRP": Product_MRP,
    "Store_Size": Store_Size,
    "Store_Location_City_Type": Store_Location_City_Type,
    "Store_Type": Store_Type,
    "Product_Id_char": Product_Id_char.split(" ")[0],  # keep only the two-letter code
    "Store_Age_Years": Store_Age_Years,
    "Product_Type_Category": Product_Type_Category,
}

# ---------------- Online prediction ----------------
if st.button("Predict Sales", type="primary"):
    try:
        response = requests.post(f"{BACKEND_URL}/v1/predict", json=input_data, timeout=60)
        if response.status_code == 200:
            result = response.json()
            st.success(f"Predicted Sales Revenue: {result['Predicted_Sales']:,.2f}")
        else:
            st.error(f"API request failed with status code {response.status_code}.")
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach the backend API. Details: {e}")

# ---------------- Batch prediction ----------------
st.header("Batch Prediction")
st.write(
    "Upload a CSV file containing the columns: Product_Weight, Product_Sugar_Content, "
    "Product_Allocated_Area, Product_MRP, Store_Size, Store_Location_City_Type, Store_Type, "
    "Product_Id_char, Store_Age_Years, Product_Type_Category."
)
file = st.file_uploader("Upload CSV file", type=["csv"])
if file is not None:
    if st.button("Predict for Batch", type="primary"):
        try:
            response = requests.post(f"{BACKEND_URL}/v1/predictbatch", files={"file": file}, timeout=120)
            if response.status_code == 200:
                results_df = pd.DataFrame(response.json())
                st.subheader("Batch Prediction Results")
                st.dataframe(results_df)
            else:
                st.error(f"API request failed with status code {response.status_code}.")
        except requests.exceptions.RequestException as e:
            st.error(f"Could not reach the backend API. Details: {e}")
