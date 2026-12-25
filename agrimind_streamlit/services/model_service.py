from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from .paths import MODEL_DIR

MODEL_FILES = {
    "crop": MODEL_DIR / "crop_recommendation_model.pkl",
    "irrigation": MODEL_DIR / "irrigation_prediction_model.pkl",
    "yield": MODEL_DIR / "crop_yield_prediction_model.pkl",
    "yield_scaler": MODEL_DIR / "crop_yield_scaler.pkl",
}

CROP_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

IRRIGATION_FEATURES = [
    "Soil_Type", "Soil_pH", "Soil_Moisture", "Organic_Carbon",
    "Electrical_Conductivity", "Temperature_C", "Humidity", "Rainfall_mm",
    "Sunlight_Hours", "Wind_Speed_kmh", "Crop_Type", "Crop_Growth_Stage",
    "Season", "Irrigation_Type", "Water_Source", "Field_Area_hectare",
    "Mulching_Used", "Previous_Irrigation_mm", "Region",
]

YIELD_FEATURES = [
    "soil_ph", "soil_moisture", "avg_temperature", "total_rainfall",
    "fertilizer_amount", "pesticide_usage", "sunlight_hours",
    "nitrogen_content", "phosphorus_content", "potassium_content",
    "irrigation_frequency", "month_sin", "month_cos",
    "crop_type_Corn", "crop_type_Rice", "crop_type_Soybean", "crop_type_Wheat",
    "region_East", "region_North", "region_South", "region_West",
    "season_Spring", "season_Summer",
]

IRRIGATION_OPTIONS = {
    "Soil_Type": ["Clay", "Loamy", "Sandy", "Silt"],
    "Crop_Type": ["Cotton", "Maize", "Potato", "Rice", "Sugarcane", "Wheat"],
    "Crop_Growth_Stage": ["Flowering", "Harvest", "Sowing", "Vegetative"],
    "Season": ["Kharif", "Rabi", "Zaid"],
    "Irrigation_Type": ["Canal", "Drip", "Rainfed", "Sprinkler"],
    "Water_Source": ["Groundwater", "Rainwater", "Reservoir", "River"],
    "Mulching_Used": ["No", "Yes"],
    "Region": ["Central", "East", "North", "South", "West"],
}

YIELD_OPTIONS = {
    "crop_type": ["Barley", "Corn", "Rice", "Soybean", "Wheat"],
    "region": ["Central", "East", "North", "South", "West"],
    "season": ["Autumn", "Spring", "Summer"],
}

@st.cache_resource(show_spinner="Loading trained ML models...")
def load_model(path_string: str):
    return joblib.load(path_string)

def model_status():
    result = {}
    for key in ("crop", "irrigation", "yield", "yield_scaler"):
        path = MODEL_FILES[key]
        result[key] = {
            "path": str(path),
            "exists": path.is_file(),
            "ready": path.is_file(),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 1) if path.is_file() else None,
        }
    return result

def get_model(name: str):
    path = MODEL_FILES[name]
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing artifact: {path}. Place the original models folder beside agrimind_streamlit."
        )
    return load_model(str(path))

def predict_crop(values: dict):
    model = get_model("crop")
    frame = pd.DataFrame([[values[k] for k in CROP_FEATURES]], columns=CROP_FEATURES)
    prediction = str(model.predict(frame)[0])
    probabilities = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(frame)[0]
        probabilities = sorted(
            [{"crop": str(label), "probability": float(prob)}
             for label, prob in zip(model.classes_, probs)],
            key=lambda x: x["probability"],
            reverse=True,
        )
    return prediction, probabilities

def predict_irrigation(values: dict):
    model = get_model("irrigation")
    frame = pd.DataFrame([[values[k] for k in IRRIGATION_FEATURES]], columns=IRRIGATION_FEATURES)
    prediction = str(model.predict(frame)[0])
    probabilities = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(frame)[0]
        probabilities = sorted(
            [{"level": str(label), "probability": float(prob)}
             for label, prob in zip(model.classes_, probs)],
            key=lambda x: x["probability"],
            reverse=True,
        )
    return prediction, probabilities

def build_yield_features(values: dict):
    """Reproduce notebook feature engineering and drop_first dummy encoding."""
    month = int(values["month"])
    row = {
        "soil_ph": float(values["soil_ph"]),
        "soil_moisture": float(values["soil_moisture"]),
        "avg_temperature": float(values["avg_temperature"]),
        "total_rainfall": float(values["total_rainfall"]),
        "fertilizer_amount": float(values["fertilizer_amount"]),
        "pesticide_usage": float(values["pesticide_usage"]),
        "sunlight_hours": float(values["sunlight_hours"]),
        "nitrogen_content": float(values["nitrogen_content"]),
        "phosphorus_content": float(values["phosphorus_content"]),
        "potassium_content": float(values["potassium_content"]),
        "irrigation_frequency": int(values["irrigation_frequency"]),
        "month_sin": float(np.sin(2 * np.pi * month / 12)),
        "month_cos": float(np.cos(2 * np.pi * month / 12)),
    }
    # The notebook used pandas.get_dummies(drop_first=True).
    # Alphabetical first categories are the all-zero baselines:
    # Barley, Central, and Autumn.
    for category in ["Corn", "Rice", "Soybean", "Wheat"]:
        row[f"crop_type_{category}"] = int(values["crop_type"] == category)
    for category in ["East", "North", "South", "West"]:
        row[f"region_{category}"] = int(values["region"] == category)
    for category in ["Spring", "Summer"]:
        row[f"season_{category}"] = int(values["season"] == category)

    frame = pd.DataFrame([[row[name] for name in YIELD_FEATURES]], columns=YIELD_FEATURES)
    return frame

def predict_yield(values: dict):
    model = get_model("yield")
    scaler = get_model("yield_scaler")
    frame = build_yield_features(values)

    expected = list(getattr(scaler, "feature_names_in_", YIELD_FEATURES))
    if expected != YIELD_FEATURES:
        raise ValueError("The saved scaler feature schema differs from the inspected training schema.")

    scaled = scaler.transform(frame)
    prediction = float(model.predict(scaled)[0])
    return prediction, frame
