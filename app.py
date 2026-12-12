"""House price prediction app (Streamlit).

Everything the app shows about the model comes from model_meta.json: the feature
order, each feature's range, the target unit, the metrics and the comparison
table. The scaler and the Random Forest are loaded from the saved file.

Run it with:  streamlit run app.py
"""

import io
import json
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

# the saved model file is not in the repo (about 21 MB compressed), so the app
# downloads it once and keeps it in memory
MODEL_URL = "https://drive.google.com/uc?export=download&id=1ux7a1qenqMN4e8cEkxB3TWaqdyxt-H3e"

# friendly English labels for the 8 features
LABELS = {
    "MedInc": "Median income of the block group (x $10,000)",
    "HouseAge": "Average house age (years)",
    "AveRooms": "Average rooms per household",
    "AveBedrms": "Average bedrooms per household",
    "Population": "Population of the block group",
    "AveOccup": "Average occupants per household",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
}


def label(feature):
    # unknown columns fall back to their raw name
    return LABELS.get(feature, feature)


@st.cache_resource
def load_model(model_url=MODEL_URL):
    # the url is an argument so the cache keys on it: a new model means a new entry
    model_path = BASE_DIR / "model.joblib"
    if model_path.exists():
        saved = joblib.load(model_path)
    else:
        # the file is not in the repo, so download it once and keep it in memory
        response = requests.get(model_url, timeout=180)
        response.raise_for_status()
        saved = joblib.load(io.BytesIO(response.content))
    return saved["scaler"], saved["model"]


@st.cache_data
def load_meta():
    # the settings file: features, ranges, metrics and the comparison table
    return json.loads((BASE_DIR / "model_meta.json").read_text(encoding="utf-8"))


def build_inputs(meta):
    # one control per feature, using the min, median and max from the training data
    features = meta["feature_order"]
    stats = meta.get("feature_stats", {})
    values = {}
    columns = st.columns(2)
    for index, feature in enumerate(features):
        info = stats.get(feature, {})
        low = info.get("min")
        median = info.get("median")
        high = info.get("max")
        with columns[index % 2]:
            span = (high - low) if (low is not None and high is not None) else 1
            step = 1.0 if span <= 20 else 10.0
            values[feature] = float(st.number_input(
                label(feature),
                min_value=float(low),
                max_value=float(high),
                value=float(median),
                step=step,
                key=f"in_{feature}",
            ))
    return values


st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")

try:
    scaler, model = load_model()
    meta = load_meta()
except Exception as exc:  # noqa: BLE001 - show the real reason instead of a blank page
    st.error(f"Could not load the model or the settings file: {exc}")
    st.stop()

DATASET = meta.get("dataset_name", "House price dataset")
MULTIPLIER = float(meta.get("target_multiplier", 1) or 1)
TARGET = meta.get("target_name", "price")

st.title(f"House Price Prediction - {DATASET}")
if meta.get("data_source"):
    st.caption(f"Dataset: {DATASET}. Source: {meta['data_source']}")

with st.sidebar:
    st.header("Model")
    st.write(f"**{meta.get('model_name', 'unknown')}**")
    st.write(f"R2 = {meta.get('r2', float('nan')):.4f}")
    st.write(f"RMSE = {meta.get('rmse', float('nan')) * MULTIPLIER:,.0f} USD")
    st.write(f"MAE = {meta.get('mae', float('nan')) * MULTIPLIER:,.0f} USD")
    st.write(f"Rows used for training: {meta.get('train_rows', 'n/a')}")
    st.caption(f"Target: {TARGET} (model unit: {meta.get('target_unit', '')})")

st.subheader("Block group features")
values = build_inputs(meta)

# the prediction follows the inputs: no button, it updates on every change
row = pd.DataFrame([values], columns=meta["feature_order"])
scaled_row = scaler.transform(row)
prediction = float(model.predict(scaled_row)[0])
price = prediction * MULTIPLIER

st.subheader("Predicted price")
left, middle, right = st.columns(3)
left.metric("Predicted price", f"{price:,.0f} $")
middle.metric("Typical error (MAE)", f"{meta.get('mae', float('nan')) * MULTIPLIER:,.0f} $")
right.metric("Model", str(meta.get("model_name", "")))
st.markdown(f"**Predicted median house value: {price:,.0f} dollars**")
st.caption(
    f"The model output is {prediction:.4f} in units of $100,000, so the price is "
    f"{prediction:.4f} x 100,000 = {price:,.0f} dollars. The target in this dataset "
    "is capped at 5.0 ($500,000), so very expensive areas are underestimated."
)

st.divider()
st.subheader("Model comparison")
comparison = meta.get("model_comparison")
if comparison:
    table = pd.DataFrame(comparison)
    st.dataframe(table.rename(columns={"RMSE": "RMSE (model unit)", "MAE": "MAE (model unit)"}),
                 hide_index=True)
    st.caption("These numbers come from the notebook run on the same 4,128 test rows.")
else:
    st.info("model_meta.json has no comparison table.")
