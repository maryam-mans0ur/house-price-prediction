"""House price prediction app (Streamlit).

It follows the notebook: the same 8 features, the StandardScaler that was fitted
on the training rows, and the Random Forest model. Both are saved together in
model/model.joblib by train_model.py.

Run it with:  streamlit run app.py
"""

import io
import os

import joblib
import pandas as pd
import requests
import streamlit as st

# the saved file holds the scaler and the model together
MODEL_PATH = "model/model.joblib"

# the model file is not in the repo (it is about 21 MB compressed), so the app downloads it once
MODEL_URL = "https://drive.google.com/uc?export=download&id=1ux7a1qenqMN4e8cEkxB3TWaqdyxt-H3e"

# the 8 features, in the same order as in the notebook
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]


@st.cache_resource
def load_model(model_url=MODEL_URL):
    # the url is an argument so the cache keys on it: a new model means a new entry
    # load the scaler and the model that train_model.py saved
    if os.path.exists(MODEL_PATH):
        saved = joblib.load(MODEL_PATH)
    else:
        # the file is not in the repo, so download it once and keep it in memory
        response = requests.get(model_url, timeout=180)
        response.raise_for_status()
        saved = joblib.load(io.BytesIO(response.content))
    return saved["scaler"], saved["model"]


scaler, model = load_model()

st.title("House Price Prediction - California Housing")
st.write("Enter the values of a California block group, then press Predict. "
         "The model is a Random Forest with 100 trees (test R2 = 0.8053).")

# one input box per feature, with ranges taken from the dataset
med_inc = st.number_input("Median income of the block group (x $10,000)",
                          min_value=0.5, max_value=15.0, value=3.9, step=0.1)
house_age = st.number_input("Average house age (years)",
                            min_value=1.0, max_value=52.0, value=29.0, step=1.0)
ave_rooms = st.number_input("Average rooms per household",
                            min_value=0.8, max_value=10.0, value=5.4, step=0.1)
ave_bedrms = st.number_input("Average bedrooms per household",
                             min_value=0.3, max_value=2.0, value=1.1, step=0.1)
population = st.number_input("Population of the block group",
                             min_value=3, max_value=5000, value=1425, step=1)
ave_occup = st.number_input("Average occupants per household",
                            min_value=0.7, max_value=6.0, value=3.1, step=0.1)
latitude = st.number_input("Latitude",
                           min_value=32.5, max_value=42.0, value=35.6, step=0.01)
longitude = st.number_input("Longitude",
                            min_value=-124.4, max_value=-114.3, value=-119.6, step=0.01)

if st.button("Predict"):
    # put the inputs in one row with the same column names as the training data
    row = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude,
    }])[FEATURES]

    # scale the row with the training scaler, then predict
    scaled_row = scaler.transform(row)
    prediction = float(model.predict(scaled_row)[0])

    # the model works in units of $100,000, so multiply to get dollars
    price = prediction * 100000
    st.success(f"Predicted median house value: ${price:,.0f}")
    st.caption(f"The model output is {prediction:.3f} in units of $100,000, "
               f"so the price is {prediction:.3f} x 100,000 = ${price:,.0f}. "
               "The target in this dataset is capped at 5.0 ($500,000), so very "
               "expensive areas are underestimated.")
