import pandas as pd
import streamlit as st
from .paths import CROP_DATA, YIELD_DATA, IRRIGATION_DATA

@st.cache_data(show_spinner=False)
def load_crop_data():
    return pd.read_csv(CROP_DATA) if CROP_DATA.exists() else pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_yield_data():
    return pd.read_csv(YIELD_DATA) if YIELD_DATA.exists() else pd.DataFrame()

@st.cache_data(show_spinner="Loading irrigation dataset sample...")
def load_irrigation_data(nrows=100_000):
    return pd.read_csv(IRRIGATION_DATA, nrows=nrows) if IRRIGATION_DATA.exists() else pd.DataFrame()
