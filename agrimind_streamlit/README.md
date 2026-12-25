# AgriMind AI — Streamlit Local Dashboard

A local Streamlit interface for the **existing** AgriMind AI trained models. This app does not train models and does not call Railway, Vercel, or any remote API.

## 1. Expected folder placement

Extract/copy the `agrimind_streamlit` folder into the root of your existing project, next to `models` and `Data`:

```text
AgriMind-AI/
├── Data/
├── models/
│   ├── crop_recommendation_model.pkl
│   ├── irrigation_prediction_model.pkl
│   ├── crop_yield_prediction_model.pkl
│   └── crop_yield_scaler.pkl
└── agrimind_streamlit/
    ├── app.py
    ├── pages/
    ├── services/
    ├── styles/
    └── requirements.txt
```

The app searches parent directories for the existing `models` folder. It reads the existing CSV files for the Insights page.

## 2. Install

Use the same Python environment that successfully loads the original model artifacts (the inspection report showed Python 3.11.3, scikit-learn 1.9.1, NumPy 2.4.6, pandas 3.0.5, and joblib 1.6.0).

From the project root:

```powershell
py -3.11 -m venv .venv-streamlit
.\.venv-streamlit\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r .\agrimind_streamlit\requirements.txt
```

If your current environment already has the exact compatible packages and loads the models, you can install only Streamlit and Plotly instead of creating a new environment.

## 3. Run

From the existing project root:

```powershell
streamlit run .\agrimind_streamlit\app.py
```

## 4. Model behavior and feature contracts

- Crop model: `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`.
- Irrigation model: the original 19-column input contract, passed to the saved Pipeline so its fitted OneHotEncoder performs categorical preprocessing.
- Yield model: 23 features in the scaler's original order. The app recreates `month_sin`/`month_cos` and the notebook's `get_dummies(drop_first=True)` baseline categories (Barley, Central, Autumn), then uses the saved scaler before Linear Regression.

The yield training data's `sunlight_hours` values are approximately 1000–3000, so the UI uses that scale. This is intentionally not silently converted to a daily 8-hour value.

## 5. Notes

- All predictions are local.
- No model is retrained or overwritten.
- The 630,000-row irrigation dataset is read as a 100,000-row preview sample on the Insights page to keep the UI responsive.
- If a model artifact is missing, the corresponding prediction page reports the missing path.
- Model probability bars use `predict_proba` when supported.
- Yield output is in tons/hectare; tons/feddan is displayed using the project's conversion factor of 0.42.

## Troubleshooting

**Model load error / scikit-learn warning:** use the original training environment versions from the inspection report. Pickle/joblib artifacts can be version-sensitive.

**Model file not found:** confirm `agrimind_streamlit` is placed directly inside the project root, beside `models` and `Data`.

**PowerShell activation blocked:** run PowerShell as usual and activate the environment, or use the Python executable from your existing environment directly.
