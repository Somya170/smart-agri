"""
app.py  —  Smart Agriculture Dashboard
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from predict import (
    predict_crop, predict_fertilizer,
    get_shap_values, get_iot_data,
    get_soil_types, get_crop_types
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Agriculture AI",
    page_icon="🌾",
    layout="wide",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f5f7f0; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #e8f0e0;
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: 600;
    }
    .result-card {
        background: white;
        border-left: 5px solid #4CAF50;
        border-radius: 8px;
        padding: 16px 20px;
        margin: 10px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .fert-card {
        border-left-color: #FF9800;
    }
    .warning-card {
        border-left-color: #f44336;
    }
    .metric-label { font-size: 13px; color: #666; margin-bottom: 2px; }
    .metric-value { font-size: 28px; font-weight: 700; color: #2e7d32; }
    .confidence-bar { height: 8px; background: #e0e0e0; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("# 🌾 Smart Agriculture AI")
st.markdown("**Crop & Fertilizer Recommendation System** — powered by Random Forest")
st.divider()

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🌱 Crop Recommendation",
    "💊 Fertilizer Recommendation",
    "📊 Feature Importance (SHAP)"
])

# ════════════════════════════════════════════
# TAB 1 — CROP RECOMMENDATION
# ════════════════════════════════════════════
with tab1:
    st.subheader("Enter Soil & Climate Parameters")

    # Check IoT
    iot_data = get_iot_data()
    if iot_data:
        st.success("🔌 IoT device connected — values auto-filled from sensor!")
    else:
        st.info("📋 Manual input mode (IoT not connected)")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🪨 Soil Nutrients**")
        N = st.slider("Nitrogen (N)", 0, 140,
                      int(iot_data.get("N", 50)) if iot_data else 50)
        P = st.slider("Phosphorus (P)", 5, 145,
                      int(iot_data.get("P", 50)) if iot_data else 50)
        K = st.slider("Potassium (K)", 5, 205,
                      int(iot_data.get("K", 50)) if iot_data else 50)

    with col2:
        st.markdown("**🌡️ Climate**")
        temp = st.slider("Temperature (°C)", 8.0, 44.0,
                         float(iot_data.get("temperature", 25.0)) if iot_data else 25.0,
                         step=0.1)
        humidity = st.slider("Humidity (%)", 14.0, 100.0,
                             float(iot_data.get("humidity", 70.0)) if iot_data else 70.0,
                             step=0.1)

    with col3:
        st.markdown("**🌧️ Soil Chemistry**")
        ph = st.slider("pH Level", 3.5, 9.5,
                       float(iot_data.get("ph", 6.5)) if iot_data else 6.5,
                       step=0.1)
        rainfall = st.slider("Rainfall (mm)", 20.0, 300.0,
                             float(iot_data.get("rainfall", 100.0)) if iot_data else 100.0,
                             step=0.5)

    st.divider()

    if st.button("🔍 Predict Best Crop", type="primary", use_container_width=True):
        result = predict_crop(N, P, K, temp, humidity, ph, rainfall)
        crop = result["predicted_crop"]
        conf = result["confidence"]
        top3 = result["top3"]

        col_r1, col_r2 = st.columns([1, 1])

        with col_r1:
            card_class = "result-card" if conf >= 60 else "result-card warning-card"
            st.markdown(f"""
            <div class="{card_class}">
                <div class="metric-label">Recommended Crop</div>
                <div class="metric-value">🌾 {crop.upper()}</div>
                <div class="metric-label" style="margin-top:10px">Confidence</div>
                <div style="font-size:22px;font-weight:600;color:{'#2e7d32' if conf>=60 else '#f44336'}">
                    {conf}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            if conf < 60:
                st.warning("⚠️ Low confidence — check soil values or collect more data.")

        with col_r2:
            st.markdown("**Top 3 Predictions**")
            for i, (c, p_val) in enumerate(top3):
                bar_color = "#4CAF50" if i == 0 else "#90CAF9" if i == 1 else "#E0E0E0"
                st.markdown(f"""
                <div style="margin:6px 0">
                    <div style="display:flex;justify-content:space-between;margin-bottom:3px">
                        <span style="font-weight:{'700' if i==0 else '400'}">{c.title()}</span>
                        <span style="color:#555">{p_val}%</span>
                    </div>
                    <div class="confidence-bar">
                        <div style="height:8px;width:{p_val}%;background:{bar_color};border-radius:4px"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # Store in session for fertilizer tab
        st.session_state["predicted_crop"] = crop
        st.success(f"✅ Prediction complete! Switch to **Fertilizer Recommendation** tab to continue.")

# ════════════════════════════════════════════
# TAB 2 — FERTILIZER RECOMMENDATION
# ════════════════════════════════════════════
with tab2:
    st.subheader("Enter Field Parameters for Fertilizer Prediction")

    soil_types = get_soil_types()
    crop_types = get_crop_types()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🌍 Field Info**")
        soil_type = st.selectbox("Soil Type", soil_types)

        # Auto-fill crop from tab 1 if predicted
        default_crop_idx = 0
        if "predicted_crop" in st.session_state:
            pred = st.session_state["predicted_crop"]
            # Match to fertilizer dataset crop types
            matched = [i for i, c in enumerate(crop_types)
                       if pred.lower() in c.lower() or c.lower() in pred.lower()]
            if matched:
                default_crop_idx = matched[0]

        crop_type = st.selectbox("Crop Type", crop_types, index=default_crop_idx)
        moisture = st.slider("Soil Moisture (%)", 0, 100, 40)

    with col2:
        st.markdown("**🌡️ Climate & Nutrients**")
        temp_f = st.slider("Temperature (°C) ", 15, 45, 28)
        humidity_f = st.slider("Humidity (%) ", 30, 90, 55)
        nitrogen_f = st.slider("Nitrogen (N) ", 0, 50, 20)
        potassium_f = st.slider("Potassium (K) ", 0, 20, 5)
        phosphorous_f = st.slider("Phosphorous (P) ", 0, 45, 15)

    st.divider()

    if st.button("💊 Predict Best Fertilizer", type="primary", use_container_width=True):
        result_f = predict_fertilizer(
            temp_f, humidity_f, moisture, soil_type, crop_type,
            nitrogen_f, potassium_f, phosphorous_f
        )
        fert = result_f["predicted_fertilizer"]
        conf_f = result_f["confidence"]
        top3_f = result_f["top3"]

        col_f1, col_f2 = st.columns([1, 1])

        with col_f1:
            st.markdown(f"""
            <div class="result-card fert-card">
                <div class="metric-label">Recommended Fertilizer</div>
                <div class="metric-value" style="color:#e65100">💊 {fert}</div>
                <div class="metric-label" style="margin-top:10px">Confidence</div>
                <div style="font-size:22px;font-weight:600;color:#e65100">{conf_f}%</div>
            </div>
            """, unsafe_allow_html=True)

            # Fertilizer info cards
            fert_info = {
                "Urea": "High nitrogen fertilizer (46% N). Best for leafy growth.",
                "DAP": "Diammonium Phosphate — high P & N. Good for root development.",
                "14-35-14": "High phosphorus blend. Ideal for flowering/fruiting crops.",
                "17-17-17": "Balanced NPK fertilizer. Good for general purpose use.",
                "28-28": "Equal N & P blend. Suitable for medium fertility soils.",
                "20-20": "Balanced N & P. Light dose for moderately fertile fields.",
                "10-26-26": "High P & K, low N. Best for root crops and legumes.",
            }
            if fert in fert_info:
                st.info(f"ℹ️ {fert_info[fert]}")

        with col_f2:
            st.markdown("**Top 3 Fertilizer Options**")
            for i, (f_name, p_val) in enumerate(top3_f):
                bar_color = "#FF9800" if i == 0 else "#FFCC80" if i == 1 else "#E0E0E0"
                st.markdown(f"""
                <div style="margin:6px 0">
                    <div style="display:flex;justify-content:space-between;margin-bottom:3px">
                        <span style="font-weight:{'700' if i==0 else '400'}">{f_name}</span>
                        <span style="color:#555">{p_val}%</span>
                    </div>
                    <div class="confidence-bar">
                        <div style="height:8px;width:{p_val}%;background:{bar_color};border-radius:4px"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 3 — FEATURE IMPORTANCE
# ════════════════════════════════════════════
with tab3:
    st.subheader("Feature Importance (Crop Recommendation Model)")
    st.markdown("Which input parameter affects crop prediction the most?")

    importances = get_shap_values(50, 50, 50, 25, 70, 6.5, 100)

    # Sort
    sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    features = [k for k, _ in sorted_items]
    values   = [v for _, v in sorted_items]

    feature_labels = {
        "N": "Nitrogen (N)",
        "P": "Phosphorus (P)",
        "K": "Potassium (K)",
        "temperature": "Temperature",
        "humidity": "Humidity",
        "ph": "pH Level",
        "rainfall": "Rainfall"
    }

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#4CAF50" if v == max(values) else "#90CAF9" for v in values]
    bars = ax.barh(
        [feature_labels.get(f, f) for f in features],
        values,
        color=colors,
        edgecolor="white",
        height=0.6
    )
    ax.set_xlabel("Feature Importance (Mean Decrease Impurity)", fontsize=11)
    ax.set_title("Crop Model — Feature Importance", fontsize=13, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_facecolor("#fafafa")
    fig.patch.set_facecolor("#fafafa")

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9, color="#333")

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.markdown("""
    **How to read this chart:**
    - Longer bar = more important feature for crop prediction
    - Green bar = most important feature
    - Based on Random Forest's built-in feature importance (Mean Decrease Impurity)
    """)

    # Table view
    st.markdown("**Detailed Importance Values**")
    imp_df = pd.DataFrame({
        "Feature": [feature_labels.get(f, f) for f in features],
        "Importance": [round(v, 5) for v in values],
        "Rank": range(1, len(features)+1)
    })
    st.dataframe(imp_df.set_index("Rank"), use_container_width=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center;color:#888;font-size:12px">
    Smart Agriculture AI  •  Random Forest (Crop 92.4%) + RF (Fertilizer)  •  
    IoT-ready pipeline  •  Built with Streamlit
</div>
""", unsafe_allow_html=True)