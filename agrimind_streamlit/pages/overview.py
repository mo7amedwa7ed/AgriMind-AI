import streamlit as st
from services.model_service import model_status
from services.data_service import load_crop_data, load_yield_data

st.markdown('<div class="eyebrow">SMART AGRICULTURE PLATFORM</div>', unsafe_allow_html=True)
st.markdown("""
<div class="hero">
  <div class="hero-tag">MACHINE LEARNING · PRECISION AGRICULTURE</div>
  <h1>Grow smarter with AgriMind AI.</h1>
  <p>An intelligent agriculture decision-support experience for crop selection,
  irrigation planning, and yield estimation — powered by your existing trained ML models.</p>
</div>
""", unsafe_allow_html=True)
st.write("")
status = model_status()
crop_df, yield_df = load_crop_data(), load_yield_data()
ready = sum(1 for k in ("crop","irrigation","yield") if status[k]["ready"])
c1,c2,c3,c4 = st.columns(4)
for col, label, value, note in [
    (c1,"Trained models",f"{ready}/3","Local artifacts detected"),
    (c2,"Crop records",f"{len(crop_df):,}" if not crop_df.empty else "—","Crop recommendation dataset"),
    (c3,"Yield records",f"{len(yield_df):,}" if not yield_df.empty else "—","Yield training dataset"),
    (c4,"Crop classes","22","Supported crop categories"),
]:
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',unsafe_allow_html=True)

st.write("")
st.markdown("## Explore the platform")
st.markdown('<div class="page-subtitle">Choose a machine learning workflow to get started.</div>', unsafe_allow_html=True)
cols = st.columns(3)
cards = [
    ("🌱","Crop Recommendation","Find a suitable crop from NPK, temperature, humidity, soil pH, and rainfall.","Crop model · Random Forest"),
    ("💧","Smart Irrigation","Estimate irrigation need using soil, weather, crop, and field conditions.","Irrigation pipeline · Random Forest"),
    ("🌾","Yield Prediction","Estimate crop productivity from soil, nutrients, climate, crop, region, and season.","Yield model · Linear Regression"),
]
for col, (icon,title,desc,foot) in zip(cols,cards):
    with col:
        st.markdown(f'<div class="feature-card"><div class="feature-icon">{icon}</div><div class="feature-title">{title}</div><div class="feature-desc">{desc}</div><div class="small-muted">{foot}</div></div>',unsafe_allow_html=True)

st.write("")
st.markdown("## Local model status")
for key, label in [("crop","Crop recommendation"),("irrigation","Irrigation prediction"),("yield","Yield prediction"),("yield_scaler","Yield scaler")]:
    item = status[key]
    cols = st.columns([2,2,1])
    cols[0].write(label)
    cols[1].caption(item["path"])
    cols[2].success("Available") if item["ready"] else cols[2].error("Missing")
st.caption("All predictions run locally from the model artifacts in your existing project. No hosted API is used.")
