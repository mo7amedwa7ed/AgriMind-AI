import streamlit as st
import pandas as pd
from services.model_service import predict_yield, YIELD_OPTIONS

st.markdown('<div class="eyebrow">MACHINE LEARNING MODULE 03</div>',unsafe_allow_html=True)
st.title("Crop Yield Prediction")
st.markdown('<div class="page-subtitle">Estimate yield using the saved Linear Regression model and its original StandardScaler.</div>',unsafe_allow_html=True)

with st.form("yield_form"):
    st.markdown("### Soil and environmental conditions")
    c1,c2,c3,c4 = st.columns(4)
    soil_ph = c1.number_input("Soil pH",0.0,14.0,6.5,0.01)
    moisture = c2.number_input("Soil moisture",0.0,100.0,30.0,0.1)
    temp = c3.number_input("Average temperature (°C)",-5.0,60.0,25.0,0.1)
    rainfall = c4.number_input("Total rainfall (mm)",0.0,5000.0,600.0,1.0)
    c1,c2,c3,c4 = st.columns(4)
    fertilizer = c1.number_input("Fertilizer amount",0.0,1000.0,150.0,1.0)
    pesticide = c2.number_input("Pesticide usage",0.0,100.0,5.0,0.1)
    sunlight = c3.number_input("Sunlight exposure (training-data scale)",1000.0,3000.0,2000.0,10.0,
                               help="The training dataset contains sunlight_hours values approximately from 1000 to 3000. Enter values on that same scale.")
    frequency = c4.number_input("Irrigation frequency",1,20,3,1)
    c1,c2,c3 = st.columns(3)
    nitrogen = c1.number_input("Nitrogen content",0.0,10.0,1.5,0.01)
    phosphorus = c2.number_input("Phosphorus content",0.0,10.0,0.8,0.01)
    potassium = c3.number_input("Potassium content",0.0,10.0,1.2,0.01)
    st.markdown("### Crop and seasonal context")
    c1,c2,c3,c4 = st.columns(4)
    crop = c1.selectbox("Crop type",YIELD_OPTIONS["crop_type"])
    region = c2.selectbox("Region",YIELD_OPTIONS["region"])
    season = c3.selectbox("Season",YIELD_OPTIONS["season"])
    month = c4.selectbox("Harvest month",list(range(1,13)),index=5,format_func=lambda x: pd.Timestamp(2024,x,1).strftime("%B"))
    submitted = st.form_submit_button("🌾 Predict crop yield",use_container_width=True)

if submitted:
    values = {
        "soil_ph":soil_ph,"soil_moisture":moisture,"avg_temperature":temp,
        "total_rainfall":rainfall,"fertilizer_amount":fertilizer,
        "pesticide_usage":pesticide,"sunlight_hours":sunlight,
        "nitrogen_content":nitrogen,"phosphorus_content":phosphorus,
        "potassium_content":potassium,"irrigation_frequency":frequency,
        "crop_type":crop,"region":region,"season":season,"month":month,
    }
    try:
        with st.spinner("Applying original feature engineering, scaling, and regression..."):
            prediction, feature_frame = predict_yield(values)
        st.session_state["yield_result"] = (prediction,values,feature_frame)
    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")

if "yield_result" in st.session_state:
    prediction, values, feature_frame = st.session_state["yield_result"]
    st.write("")
    st.markdown("### Prediction result")
    if prediction < 0:
        st.warning("The regression model returned a negative estimate. Review the inputs and note that this model is an estimate, not a physical constraint.")
    c1,c2 = st.columns([1,1])
    with c1:
        st.markdown(f'<div class="result-panel"><div class="result-label">PREDICTED YIELD</div><div class="result-value">{prediction:,.3f} t/ha</div><div class="result-caption">Tons per hectare · original model output</div></div>',unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Estimated tons per feddan</div><div class="metric-value">{prediction*0.42:,.3f}</div><div class="metric-note">Converted using 1 hectare ≈ 2.381 feddans (× 0.42)</div></div>',unsafe_allow_html=True)
    with st.expander("Inspect the 23 engineered model features"):
        st.dataframe(feature_frame.T.rename(columns={0:"Model input"}),use_container_width=True)
    with st.expander("Review submitted values"):
        st.dataframe(pd.DataFrame({"Feature":list(values.keys()),"Value":list(values.values())}),hide_index=True,use_container_width=True)
    st.caption("Yield output is an estimate based on the model's training distribution. It should not be treated as a guaranteed harvest.")
