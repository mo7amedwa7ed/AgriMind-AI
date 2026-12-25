import streamlit as st
import pandas as pd
import plotly.express as px
from services.model_service import predict_crop

st.markdown('<div class="eyebrow">MACHINE LEARNING MODULE 01</div>',unsafe_allow_html=True)
st.title("Crop Recommendation")
st.markdown('<div class="page-subtitle">Evaluate soil nutrients and environmental conditions to identify a suitable crop.</div>',unsafe_allow_html=True)

with st.form("crop_form"):
    st.markdown("### Soil nutrient profile")
    a,b,c = st.columns(3)
    n = a.number_input("Nitrogen (N)",0.0,200.0,90.0,1.0)
    p = b.number_input("Phosphorus (P)",0.0,200.0,42.0,1.0)
    k = c.number_input("Potassium (K)",0.0,250.0,43.0,1.0)
    st.markdown("### Environmental conditions")
    d,e,f,g = st.columns(4)
    temp = d.number_input("Temperature (°C)",-5.0,60.0,25.0,0.1)
    humidity = e.number_input("Humidity (%)",0.0,100.0,80.0,0.1)
    ph = f.number_input("Soil pH",0.0,14.0,6.5,0.1)
    rainfall = g.number_input("Rainfall (mm)",0.0,1000.0,200.0,1.0)
    submitted = st.form_submit_button("🌱 Recommend a crop",use_container_width=True)

if submitted:
    values = {"N":n,"P":p,"K":k,"temperature":temp,"humidity":humidity,"ph":ph,"rainfall":rainfall}
    try:
        with st.spinner("Analyzing conditions with the trained Random Forest model..."):
            prediction, probabilities = predict_crop(values)
        st.session_state["crop_result"] = (prediction, probabilities, values)
    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")

if "crop_result" in st.session_state:
    prediction, probabilities, values = st.session_state["crop_result"]
    st.write("")
    st.markdown("### Prediction result")
    left,right = st.columns([1,1.4])
    with left:
        st.markdown(f'<div class="result-panel"><div class="result-label">RECOMMENDED CROP</div><div class="result-value">{prediction.replace("_"," ").title()}</div><div class="result-caption">Predicted by your saved Random Forest classifier</div></div>',unsafe_allow_html=True)
    with right:
        st.markdown("**Your submitted conditions**")
        st.dataframe(pd.DataFrame({"Parameter":list(values.keys()),"Value":list(values.values())}),hide_index=True,use_container_width=True)
    if probabilities:
        st.markdown("### Model class probabilities")
        prob_df = pd.DataFrame(probabilities[:10])
        prob_df["probability_pct"] = prob_df["probability"]*100
        fig = px.bar(prob_df.sort_values("probability_pct"),x="probability_pct",y="crop",orientation="h",
                     labels={"probability_pct":"Model probability (%)","crop":"Crop"},
                     color="probability_pct",color_continuous_scale=["#A3C76D","#1F6B45"])
        fig.update_layout(height=390,margin=dict(l=10,r=10,t=20,b=10),coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Probabilities are the classifier's predict_proba outputs, not a guarantee of agricultural success.")
