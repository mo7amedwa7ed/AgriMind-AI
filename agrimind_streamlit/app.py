from pathlib import Path
import streamlit as st

from services.paths import PROJECT_ROOT
from services.model_service import model_status
from styles.theme import load_css

st.set_page_config(
    page_title="AgriMind AI | Smart Agriculture",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css()

PAGES = [
    st.Page("pages/overview.py", title="Overview", icon="🏡", default=True),
    st.Page("pages/crop.py", title="Crop Recommendation", icon="🌱"),
    st.Page("pages/irrigation.py", title="Smart Irrigation", icon="💧"),
    st.Page("pages/yield_prediction.py", title="Yield Prediction", icon="🌾"),
    st.Page("pages/insights.py", title="Agricultural Insights", icon="📊"),
    st.Page("pages/about.py", title="About AgriMind", icon="ℹ️"),
]

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">🌿</div>
            <div>
                <div class="brand-name">AgriMind <span>AI</span></div>
                <div class="brand-subtitle">SMART AGRICULTURE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-caption">WORKSPACE</div>', unsafe_allow_html=True)
    status = model_status()
    ready = sum(1 for value in status.values() if value["ready"])
    st.markdown(
        f'<div class="status-card"><span class="status-dot"></span>'
        f'<span><b>{ready}/3</b> ML models available</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("AgriMind AI · Local Edition")
    st.caption("AI-Powered Smart Agriculture")

pg = st.navigation(PAGES)
pg.run()
