"""House price predictor (Streamlit).

The app reads everything about the model from model_meta.json: the feature list,
each feature's range, the target unit, the metrics, the comparison table and the
data source. Nothing about a particular dataset is hard-coded, so pointing the
app at another model means dropping in a new model.joblib + model_meta.json pair.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

# Friendly labels only. Unknown columns fall back to their raw name.
LABELS = {
    # California Housing
    "MedInc": "متوسط دخل الأسر (عشرات الآلاف من الدولارات)",
    "HouseAge": "متوسط عمر البيوت (سنة)",
    "AveRooms": "متوسط عدد الغرف لكل أسرة",
    "AveBedrms": "متوسط عدد غرف النوم لكل أسرة",
    "Population": "عدد سكان المنطقة",
    "AveOccup": "متوسط عدد أفراد الأسرة",
    "Latitude": "خط العرض",
    "Longitude": "خط الطول",
    # Madrid (kept so the same app still works with the older artifacts)
    "sq_mt_built": "المساحة المبنية (م²)",
    "n_rooms": "عدد الغرف",
    "n_bathrooms": "عدد الحمامات",
    "floor_num": "الدور (0 = أرضي، -1 = تحت الأرض)",
    "house_age": "عمر العقار (سنة)",
    "energy_rating": "تصنيف الطاقة (A=7 ... G=1)",
}


def label(feature):
    return LABELS.get(feature, feature)


MODEL_URL = "https://drive.google.com/uc?export=download&id=1qTdmzga2Hol7DtcQwne7iFEx7MGv9GBb"


@st.cache_resource
def load_artifacts():
    model_path = BASE_DIR / "model.joblib"
    if model_path.exists():
        model = joblib.load(model_path)
    else:
        # model.joblib is not committed: fetch it once from Drive and keep it in memory.
        import io

        import requests

        response = requests.get(MODEL_URL, timeout=120)
        response.raise_for_status()
        model = joblib.load(io.BytesIO(response.content))
    meta = json.loads((BASE_DIR / "model_meta.json").read_text(encoding="utf-8"))
    return model, meta


def build_inputs(meta):
    """One control per feature the model expects, bounded by training values."""
    features = meta["feature_order"]
    stats = meta.get("feature_stats", {})
    values = {}
    columns = st.columns(2)
    for index, feature in enumerate(features):
        info = stats.get(feature, {})
        low, median, high = info.get("min"), info.get("median"), info.get("max")
        with columns[index % 2]:
            if low is not None and high is not None and low >= 0 and high <= 1:
                values[feature] = 1.0 if st.checkbox(
                    label(feature), value=bool(median), key=f"in_{feature}") else 0.0
            else:
                span = (high - low) if (high is not None and low is not None) else 1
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
    model, meta = load_artifacts()
except Exception as exc:  # noqa: BLE001 - surface the real reason to the user
    st.error(f"مش قادر أحمّل الموديل أو ملف الإعدادات: {exc}")
    st.stop()

DATASET = meta.get("dataset_name", "House price dataset")
DATA_SOURCE = meta.get("data_source", "")
MULTIPLIER = float(meta.get("target_multiplier", 1) or 1)
TARGET = meta.get("target_name", "price")

st.title(f"House Price Prediction — {DATASET}")
if DATA_SOURCE:
    st.caption(f"Dataset: {DATASET}. Source: {DATA_SOURCE}")

with st.sidebar:
    st.header("الموديل")
    st.write(f"**{meta.get('model_name', 'unknown')}**")
    st.write(f"R² = {meta.get('r2', float('nan')):.3f}")
    st.write(f"RMSE = {meta.get('rmse', float('nan')) * MULTIPLIER:,.0f} USD")
    st.write(f"MAE = {meta.get('mae', float('nan')) * MULTIPLIER:,.0f} USD")
    st.write(f"Rows used for training: {meta.get('train_rows', 'n/a')}")
    st.caption(f"Target: {TARGET} (model unit: {meta.get('target_unit', '')})")

st.subheader("خصائص المنطقة / العقار")
values = build_inputs(meta)

row = pd.DataFrame([values], columns=meta["feature_order"])
prediction = float(model.predict(row)[0])
usd = prediction * MULTIPLIER

st.subheader("السعر المتوقع")
left, middle, right = st.columns(3)
left.metric("Predicted price", f"{usd:,.0f} $")
middle.metric("Typical error (MAE)", f"{meta.get('mae', float('nan')) * MULTIPLIER:,.0f} $")
right.metric("Model", str(meta.get("model_name", "")))
st.markdown(f"**السعر المتوقع للعقار ده: {usd:,.0f} دولار**")

st.divider()
st.subheader("نتائج المقارنة بين الموديلات")
comparison = meta.get("model_comparison")
if comparison:
    table = pd.DataFrame(comparison)
    rename = {"R2": "R²", "RMSE": "RMSE (model unit)", "MAE": "MAE (model unit)"}
    st.dataframe(table.rename(columns=rename), hide_index=True)
    st.caption("الأرقام دي من تشغيل الـ Notebook على نفس مجموعة الاختبار (20%).")
else:
    st.info("ملف model_meta.json مفيهوش جدول مقارنة.")
