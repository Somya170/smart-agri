"""
predict.py
Core prediction engine.
Supports:
  - Manual input  (dict)
  - CSV row       (for testing)
  - IoT live feed (replace get_iot_data() with your serial/MQTT reader)
"""

import joblib
import numpy as np
import os

MODELS_DIR = "models"

# ─────────────────────────────────────────────
# Load all models once at import time
# ─────────────────────────────────────────────
def _load(name):
    path = os.path.join(MODELS_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}\nRun train_models.py first.")
    return joblib.load(path)

crop_model    = _load("crop_model.pkl")
crop_scaler   = _load("crop_scaler.pkl")
crop_le       = _load("crop_label_encoder.pkl")

fert_model    = _load("fert_model.pkl")
fert_scaler   = _load("fert_scaler.pkl")
fert_le       = _load("fert_label_encoder.pkl")
soil_le       = _load("soil_label_encoder.pkl")
crop_type_le  = _load("crop_type_label_encoder.pkl")

CROP_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
FERT_FEATURES = [
    "Temparature", "Humidity", "Moisture",
    "Soil Type Enc", "Crop Type Enc",
    "Nitrogen", "Potassium", "Phosphorous"
]

# ─────────────────────────────────────────────
# IoT DATA SOURCE (swap this for live device)
# ─────────────────────────────────────────────
def get_iot_data():
    """
    FUTURE: Replace this with your actual IoT reader.

    Example for serial port:
        import serial, json
        ser = serial.Serial('COM3', 9600, timeout=2)
        line = ser.readline().decode().strip()
        return json.loads(line)

    Example for MQTT:
        # Subscribe to topic and return last payload dict

    For now returns None → UI falls back to manual input.
    """
    return None


# ─────────────────────────────────────────────
# CROP PREDICTION
# ─────────────────────────────────────────────
def predict_crop(N, P, K, temperature, humidity, ph, rainfall):
    """
    Returns dict with:
      - predicted_crop  : str
      - confidence      : float (0–100)
      - top3            : list of (crop, confidence%)
    """
    X = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    X_scaled = crop_scaler.transform(X)

    proba = crop_model.predict_proba(X_scaled)[0]
    pred_idx = np.argmax(proba)

    top3_idx = np.argsort(proba)[::-1][:3]
    top3 = [(crop_le.classes_[i], round(proba[i]*100, 1)) for i in top3_idx]

    return {
        "predicted_crop": crop_le.classes_[pred_idx],
        "confidence": round(proba[pred_idx] * 100, 1),
        "top3": top3,
    }


# ─────────────────────────────────────────────
# FERTILIZER PREDICTION
# ─────────────────────────────────────────────
def predict_fertilizer(temperature, humidity, moisture, soil_type, crop_type,
                        nitrogen, potassium, phosphorous):
    """
    Returns dict with:
      - predicted_fertilizer : str
      - confidence           : float (0–100)
      - top3                 : list of (fertilizer, confidence%)
    """
    # Encode categoricals (handle unseen labels gracefully)
    try:
        soil_enc = soil_le.transform([soil_type])[0]
    except ValueError:
        soil_enc = 0

    try:
        crop_enc = crop_type_le.transform([crop_type])[0]
    except ValueError:
        crop_enc = 0

    X = np.array([[temperature, humidity, moisture,
                   soil_enc, crop_enc,
                   nitrogen, potassium, phosphorous]])
    X_scaled = fert_scaler.transform(X)

    proba = fert_model.predict_proba(X_scaled)[0]
    pred_idx = np.argmax(proba)

    top3_idx = np.argsort(proba)[::-1][:3]
    top3 = [(fert_le.classes_[i], round(proba[i]*100, 1)) for i in top3_idx]

    return {
        "predicted_fertilizer": fert_le.classes_[pred_idx],
        "confidence": round(proba[pred_idx] * 100, 1),
        "top3": top3,
    }


# ─────────────────────────────────────────────
# SHAP FEATURE IMPORTANCE (crop model)
# ─────────────────────────────────────────────
def get_shap_values(N, P, K, temperature, humidity, ph, rainfall):
    """
    Returns feature importances from the trained Random Forest
    as a dict {feature: importance_score}.
    Uses mean decrease impurity (fast, no extra library needed).
    """
    importances = crop_model.feature_importances_
    features = CROP_FEATURES
    return dict(zip(features, [round(float(v), 4) for v in importances]))


# ─────────────────────────────────────────────
# Helper: valid label lists for UI dropdowns
# ─────────────────────────────────────────────
def get_soil_types():
    return list(soil_le.classes_)

def get_crop_types():
    return list(crop_type_le.classes_)