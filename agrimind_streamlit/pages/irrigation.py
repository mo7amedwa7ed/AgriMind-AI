import streamlit as st
import pandas as pd
import plotly.express as px
from services.model_service import predict_irrigation, IRRIGATION_OPTIONS

st.markdown('<div class="eyebrow">MACHINE LEARNING MODULE 02</div>',unsafe_allow_html=True)
st.title("Smart Irrigation")
st.markdown('<div class="page-subtitle">Estimate irrigation need from soil properties, weather, crop stage, and field management.</div>',unsafe_allow_html=True)

with st.form("irrigation_form"):
    st.markdown("### Soil profile")
    c1,c2,c3,c4 = st.columns(4)
    soil_type = c1.selectbox("Soil type",IRRIGATION_OPTIONS["Soil_Type"],index=1)
    soil_ph = c2.number_input("Soil pH",0.0,14.0,6.5,0.01)
    moisture = c3.number_input("Soil moisture",0.0,100.0,30.0,0.1)
    organic = c4.number_input("Organic carbon",0.0,10.0,1.2,0.01)
    c1,c2,c3 = st.columns(3)
    ec = c1.number_input("Electrical conductivity",0.0,20.0,1.0,0.01)
    mulching = c2.selectbox("Mulching used",IRRIGATION_OPTIONS["Mulching_Used"])
    region = c3.selectbox("Region",IRRIGATION_OPTIONS["Region"])
    st.markdown("### Weather conditions")
    c1,c2,c3,c4 = st.columns(4)
    temp = c1.number_input("Temperature (°C)",-5.0,60.0,25.0,0.1)
    humidity = c2.number_input("Humidity (%)",0.0,100.0,60.0,0.1)
    rain = c3.number_input("Rainfall (mm)",0.0,5000.0,50.0,1.0)
    sunlight = c4.number_input("Sunlight (hours)",0.0,24.0,8.0,0.1)
    wind = st.number_input("Wind speed (km/h)",0.0,150.0,12.0,0.1)
    st.markdown("### Crop and field management")
    c1,c2,c3,c4 = st.columns(4)
    crop = c1.selectbox("Crop type",IRRIGATION_OPTIONS["Crop_Type"])
    stage = c2.selectbox("Crop growth stage",IRRIGATION_OPTIONS["Crop_Growth_Stage"],index=3)
    season = c3.selectbox("Season",IRRIGATION_OPTIONS["Season"])
    irrigation_type = c4.selectbox("Irrigation type",IRRIGATION_OPTIONS["Irrigation_Type"],index=1)
    c1,c2,c3 = st.columns(3)
    source = c1.selectbox("Water source",IRRIGATION_OPTIONS["Water_Source"])
    area = c2.number_input("Field area (hectares)",0.01,10000.0,2.0,0.1)
    previous = c3.number_input("Previous irrigation (mm)",0.0,1000.0,20.0,0.5)
    submitted = st.form_submit_button("💧 Predict irrigation need",use_container_width=True)

if submitted:
    values = {
        "Soil_Type":soil_type,"Soil_pH":soil_ph,"Soil_Moisture":moisture,
        "Organic_Carbon":organic,"Electrical_Conductivity":ec,"Temperature_C":temp,
        "Humidity":humidity,"Rainfall_mm":rain,"Sunlight_Hours":sunlight,
        "Wind_Speed_kmh":wind,"Crop_Type":crop,"Crop_Growth_Stage":stage,
        "Season":season,"Irrigation_Type":irrigation_type,"Water_Source":source,
        "Field_Area_hectare":area,"Mulching_Used":mulching,
        "Previous_Irrigation_mm":previous,"Region":region,
    }
    try:
        with st.spinner("Running the saved preprocessing pipeline and classifier..."):
            prediction, probabilities = predict_irrigation(values)
        st.session_state["irrigation_result"] = (prediction,probabilities,values)
    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")

if "irrigation_result" in st.session_state:
    prediction, probabilities, values = st.session_state["irrigation_result"]
    st.write("")
    st.markdown("### Prediction result")
    st.markdown(f'<div class="result-panel"><div class="result-label">PREDICTED IRRIGATION NEED</div><div class="result-value">{prediction}</div><div class="result-caption">Output from the existing Random Forest pipeline</div></div>',unsafe_allow_html=True)
    if probabilities:
        df = pd.DataFrame(probabilities)
        df["probability_pct"] = df["probability"]*100
        fig = px.bar(df,x="level",y="probability_pct",color="level",
                     color_discrete_map={"Low":"#A3C76D","Medium":"#2E8B57","High":"#123D2A"},
                     labels={"level":"Irrigation need","probability_pct":"Model probability (%)"})
        fig.update_layout(showlegend=False,height=300,margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(fig,use_container_width=True)
    with st.expander("Review submitted input values"):
        st.dataframe(pd.DataFrame({"Feature":list(values.keys()),"Value":list(values.values())}),hide_index=True,use_container_width=True)
    st.caption("The model predicts a class (Low, Medium, or High). It does not directly calculate a water volume.")
