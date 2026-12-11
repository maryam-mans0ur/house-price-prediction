# House Price Prediction — California Housing

Model: SVR (RBF kernel, C=10, epsilon=0.1), pipeline = Imputer + StandardScaler + model.
Target: `MedHouseVal` in units of 100,000 USD (the app multiplies by 100,000 to show dollars).

**Data source:** scikit-learn `fetch_california_housing` (1990 U.S. Census)
https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html
A CSV copy of the same data (`houses_California.csv`) is in this folder so the notebook can run offline.

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Files needed next to `app.py`: `model.joblib`, `model_meta.json`.
Both are exported by the last cell of the notebook `House_Price_Prediction_Full_Parts_1_to_9 (2).ipynb`.

The app reads the feature list, the input ranges, the target unit and the
comparison table from `model_meta.json`, so it can be pointed at a different
model by replacing `model.joblib` and `model_meta.json` with files in the same format.
