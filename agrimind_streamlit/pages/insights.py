import streamlit as st
import pandas as pd
import plotly.express as px
from services.data_service import load_crop_data, load_yield_data, load_irrigation_data
from services.model_service import get_model

st.markdown('<div class="eyebrow">DATA EXPLORATION & MODEL INSIGHTS</div>',unsafe_allow_html=True)
st.title("Agricultural Insights")
st.markdown('<div class="page-subtitle">Explore the original project datasets and inspect feature signals from the trained estimators.</div>',unsafe_allow_html=True)

tab1,tab2,tab3 = st.tabs(["Crop dataset","Yield dataset","Irrigation dataset"])
with tab1:
    df = load_crop_data()
    if df.empty:
        st.warning("Crop recommendation CSV was not found.")
    else:
        a,b,c = st.columns(3)
        a.metric("Records",f"{len(df):,}")
        b.metric("Crop classes",df["label"].nunique())
        c.metric("Numeric features",len(df.select_dtypes("number").columns))
        l,r = st.columns(2)
        with l:
            counts = df["label"].value_counts().rename_axis("Crop").reset_index(name="Records")
            st.plotly_chart(px.bar(counts,x="Crop",y="Records",color="Records",color_continuous_scale=["#A3C76D","#1F6B45"]),use_container_width=True)
        with r:
            corr = df.select_dtypes("number").corr()
            st.plotly_chart(px.imshow(corr,text_auto=".2f",color_continuous_scale="Greens",aspect="auto"),use_container_width=True)
        st.markdown("**Crop dataset preview**")
        st.dataframe(df.head(12),use_container_width=True)
with tab2:
    df = load_yield_data()
    if df.empty:
        st.warning("Yield training CSV was not found.")
    else:
        a,b,c = st.columns(3)
        a.metric("Training records",f"{len(df):,}")
        b.metric("Mean yield",f'{df["yield_tpha"].mean():.2f} t/ha')
        c.metric("Yield standard deviation",f'{df["yield_tpha"].std():.2f}')
        l,r = st.columns(2)
        with l:
            by_crop = df.groupby("crop_type",as_index=False)["yield_tpha"].mean().sort_values("yield_tpha",ascending=False)
            st.plotly_chart(px.bar(by_crop,x="crop_type",y="yield_tpha",color="yield_tpha",color_continuous_scale=["#A3C76D","#1F6B45"],labels={"crop_type":"Crop","yield_tpha":"Mean yield (t/ha)"}),use_container_width=True)
        with r:
            st.plotly_chart(px.scatter(df.sample(min(1200,len(df)),random_state=42),x="fertilizer_amount",y="yield_tpha",color="crop_type",opacity=.65),use_container_width=True)
        numeric = df.select_dtypes("number").drop(columns=["id"],errors="ignore")
        st.plotly_chart(px.imshow(numeric.corr(),text_auto=".2f",color_continuous_scale="Greens",aspect="auto"),use_container_width=True)
        st.dataframe(df.head(10),use_container_width=True)
with tab3:
    df = load_irrigation_data()
    if df.empty:
        st.warning("Irrigation training CSV was not found.")
    else:
        st.info(f"Showing the first {len(df):,} rows of the 630,000-row training dataset to keep the local dashboard responsive.")
        a,b,c = st.columns(3)
        a.metric("Rows loaded",f"{len(df):,}")
        b.metric("Target classes",df["Irrigation_Need"].nunique())
        c.metric("Input features",len(df.columns)-2 if "id" in df else len(df.columns)-1)
        counts = df["Irrigation_Need"].value_counts().rename_axis("Need").reset_index(name="Records")
        l,r = st.columns(2)
        with l:
            st.plotly_chart(px.pie(counts,names="Need",values="Records",hole=.55,color="Need",color_discrete_map={"Low":"#A3C76D","Medium":"#2E8B57","High":"#123D2A"}),use_container_width=True)
        with r:
            means = df.groupby("Irrigation_Need")[["Soil_Moisture","Temperature_C","Rainfall_mm"]].mean().reset_index().melt(id_vars="Irrigation_Need",var_name="Feature",value_name="Mean")
            st.plotly_chart(px.bar(means,x="Feature",y="Mean",color="Irrigation_Need",barmode="group"),use_container_width=True)
        st.dataframe(df.head(10),use_container_width=True)

st.divider()
st.markdown("## Saved model feature importance")
selection = st.selectbox("Choose model",["Crop recommendation","Smart irrigation"])
try:
    if selection == "Crop recommendation":
        model = get_model("crop")
        names = list(model.feature_names_in_)
        values = model.feature_importances_
    else:
        pipeline = get_model("irrigation")
        names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
        values = pipeline.named_steps["classifier"].feature_importances_
    imp = pd.DataFrame({"Feature":names,"Importance":values}).sort_values("Importance",ascending=False).head(15)
    fig = px.bar(imp.sort_values("Importance"),x="Importance",y="Feature",orientation="h",
                 color="Importance",color_continuous_scale=["#A3C76D","#1F6B45"])
    fig.update_layout(height=480,coloraxis_showscale=False)
    st.plotly_chart(fig,use_container_width=True)
except Exception as exc:
    st.warning(f"Feature importance is unavailable: {exc}")

st.caption("Charts are calculated from the local CSV datasets or the loaded model artifacts. Irrigation charts use a 100,000-row preview sample.")
