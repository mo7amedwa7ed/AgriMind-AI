import streamlit as st
from pathlib import Path

def load_css():
    css_path = Path(__file__).with_name("main.css")
    css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
