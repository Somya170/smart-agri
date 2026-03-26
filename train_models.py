"""
train_models.py
Run once to train and save both ML models.

Usage:
    python train_models.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

MODELS_DIR = "models"
DATA_DIR = "data"
os.makedirs(MODELS_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. CROP RECOMMENDATION MODEL
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("  TRAINING CROP RECOMMENDATION MODEL")
print("="*50)

crop_df = pd.read_csv(os.path.join(DATA_DIR, "Crop_recommendation.csv"))
print(f"  Dataset shape : {crop_df.shape}")
print(f"  Columns       : {list(crop_df.columns)}")
print(f"  Crops         : {sorted(crop_df['label'].unique())}")

X_crop = crop_df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
y_crop = crop_df["label"]

# Label encode
crop_le = LabelEncoder()
y_crop_enc = crop_le.fit_transform(y_crop)

# Scale
crop_scaler = StandardScaler()
X_crop_scaled = crop_scaler.fit_transform(X_crop)

X_train, X_test, y_train, y_test = train_test_split(
    X_crop_scaled, y_crop_enc, test_size=0.2, random_state=42, stratify=y_crop_enc
)

crop_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,        # let trees grow fully
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)
crop_model.fit(X_train, y_train)

y_pred = crop_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n  Test Accuracy : {acc*100:.2f}%")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=crop_le.classes_))

# Save
joblib.dump(crop_model,  os.path.join(MODELS_DIR, "crop_model.pkl"))
joblib.dump(crop_scaler, os.path.join(MODELS_DIR, "crop_scaler.pkl"))
joblib.dump(crop_le,     os.path.join(MODELS_DIR, "crop_label_encoder.pkl"))
print("  Saved: models/crop_model.pkl, crop_scaler.pkl, crop_label_encoder.pkl")

# ─────────────────────────────────────────────
# 2. FERTILIZER RECOMMENDATION MODEL
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("  TRAINING FERTILIZER RECOMMENDATION MODEL")
print("="*50)

fert_df = pd.read_csv(os.path.join(DATA_DIR, "Fertilizer_Prediction.csv"))

# Clean column names (strip whitespace)
fert_df.columns = fert_df.columns.str.strip()
print(f"  Dataset shape : {fert_df.shape}")
print(f"  Columns       : {list(fert_df.columns)}")
print(f"  Fertilizers   : {sorted(fert_df['Fertilizer Name'].unique())}")

# Encode categorical columns
soil_le = LabelEncoder()
crop_type_le = LabelEncoder()
fert_le = LabelEncoder()

fert_df["Soil Type Enc"]  = soil_le.fit_transform(fert_df["Soil Type"])
fert_df["Crop Type Enc"]  = crop_type_le.fit_transform(fert_df["Crop Type"])

FERT_FEATURES = [
    "Temparature", "Humidity", "Moisture",
    "Soil Type Enc", "Crop Type Enc",
    "Nitrogen", "Potassium", "Phosphorous"
]

X_fert = fert_df[FERT_FEATURES]
y_fert = fert_le.fit_transform(fert_df["Fertilizer Name"])

fert_scaler = StandardScaler()
X_fert_scaled = fert_scaler.fit_transform(X_fert)

X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(
    X_fert_scaled, y_fert, test_size=0.2, random_state=42
)

fert_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)
fert_model.fit(X_train_f, y_train_f)

y_pred_f = fert_model.predict(X_test_f)
acc_f = accuracy_score(y_test_f, y_pred_f)
print(f"\n  Test Accuracy : {acc_f*100:.2f}%")
print("\n  Classification Report:")
print(classification_report(y_test_f, y_pred_f, target_names=fert_le.classes_))

# Save
joblib.dump(fert_model,    os.path.join(MODELS_DIR, "fert_model.pkl"))
joblib.dump(fert_scaler,   os.path.join(MODELS_DIR, "fert_scaler.pkl"))
joblib.dump(fert_le,       os.path.join(MODELS_DIR, "fert_label_encoder.pkl"))
joblib.dump(soil_le,       os.path.join(MODELS_DIR, "soil_label_encoder.pkl"))
joblib.dump(crop_type_le,  os.path.join(MODELS_DIR, "crop_type_label_encoder.pkl"))
print("  Saved: models/fert_model.pkl + encoders")

print("\n" + "="*50)
print("  ALL MODELS TRAINED & SAVED SUCCESSFULLY!")
print("="*50 + "\n")