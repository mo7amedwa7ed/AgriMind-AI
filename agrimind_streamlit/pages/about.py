import streamlit as st
from services.paths import PROJECT_ROOT
from services.model_service import model_status

st.markdown('<div class="eyebrow">ABOUT THE PROJECT</div>',unsafe_allow_html=True)
st.title("About AgriMind AI")
st.markdown('<div class="page-subtitle">Smarter agriculture. Better data-driven decisions.</div>',unsafe_allow_html=True)
st.markdown("""
<div class="panel">
<h3>What is AgriMind AI?</h3>
<p>AgriMind AI is a Smart Agriculture Decision Support System that applies Machine Learning
to three agricultural tasks: crop recommendation, irrigation-need classification, and crop-yield estimation.</p>
</div>
""",unsafe_allow_html=True)
st.write("")
st.markdown("## System architecture")
st.code("Farmer / User\n      ↓\nStreamlit Interface\n      ↓\nInput Validation & Feature Engineering\n      ↓\nExisting Trained ML Models\n      ↓\nPrediction + Visual Explanation",language="text")
st.markdown("## Machine Learning components")
st.markdown("""
- **Crop Recommendation:** Random Forest Classifier using 7 soil and environmental features.
- **Smart Irrigation:** Random Forest classifier inside a Scikit-learn Pipeline, with a fitted OneHotEncoder for categorical inputs.
- **Crop Yield:** Linear Regression using 23 engineered features and the saved StandardScaler.
""")
st.markdown("## Technology stack")
st.write("Python · Streamlit · Scikit-learn · Pandas · NumPy · Joblib · Plotly")
st.markdown("## Local artifacts")
for key,item in model_status().items():
    st.write(f"**{key}** — {'Available' if item['ready'] else 'Missing'}")
st.caption(f"Detected project root: {PROJECT_ROOT}")
st.caption("AI-Powered Smart Agriculture · AgriMind AI")
