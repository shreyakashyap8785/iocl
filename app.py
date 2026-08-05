"""
Petroleum Sector Analytics — Interactive Streamlit Dashboard
Consumption Forecasting & Pipeline Predictive Maintenance
5-Page Premium Dashboard with Full Analytics
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import base64
import joblib
import pipeline_db
import warnings
warnings.filterwarnings('ignore')

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Petroleum Sector Analytics | IOCL",
    page_icon="⛽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Load CSS ─────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
css_path = os.path.join(BASE_DIR, "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path, encoding='utf-8') as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ─── Global Fixed Footer (appears on all pages) ───────────────────────────────
st.markdown("""
<style>
/* Push content above footer */
.block-container { padding-bottom: 80px !important; }

/* Fixed orange footer bar */
.iocl-footer {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    z-index: 999999;
    background: linear-gradient(90deg, #CC4400 0%, #FF6600 40%, #FF8533 70%, #CC4400 100%);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 2rem;
    height: 48px;
    box-shadow: 0 -4px 20px rgba(255,102,0,0.35);
}
.iocl-footer-left,
.iocl-footer-left *,
.iocl-footer-left strong {
    color: #FFFFFF !important;
    font-size: 0.82rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.3px !important;
}
.iocl-footer-center,
.iocl-footer-center * {
    color: #FFE0C0 !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-align: center !important;
}
.iocl-footer-right,
.iocl-footer-right * {
    color: #FFFFFF !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    text-align: right !important;
}
.iocl-footer a { color: #FFE0C0 !important; text-decoration: none !important; }
</style>

<div class="iocl-footer">
    <div class="iocl-footer-left">
        🛢️ &nbsp;<strong>Indian Oil Corporation Ltd.</strong>
    </div>
    <div class="iocl-footer-center">
        ⚡ The Energy of India &nbsp;|&nbsp; Pehle Indian Phir Oil &nbsp;|&nbsp; Serving the Nation with Trust
    </div>
    <div class="iocl-footer-right">
        © 2026 IOCL &nbsp;|&nbsp; All Rights Reserved
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Constants ────────────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGO1_PNG = os.path.join(BASE_DIR, "logo1.png")
ASSETS_PNG = os.path.join(BASE_DIR, "assets", "iocl_logo.png")
LOGO_PATH = LOGO1_PNG if os.path.exists(LOGO1_PNG) else ASSETS_PNG
PLOTLY_TEMPLATE = "plotly_white"
COLOR_PALETTE = ['#FF6600', '#002B49', '#00A896', '#F4A261', '#E63946', '#1D3557', '#E55B00', '#FF8533']
BG_COLOR = '#FFFFFF'
GRID_COLOR = '#E2E8F0'


def load_chart_layout():
    """Return standard Plotly layout config for IOCL high-contrast bold black theme."""
    return dict(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        font=dict(family="Inter, sans-serif", color="#000000", size=13),
        title_font=dict(family="Outfit, sans-serif", color="#000000", size=16),
        xaxis=dict(
            gridcolor="#E2E8F0",
            showgrid=True,
            zerolinecolor="#E2E8F0",
            tickfont=dict(color="#000000", size=12),
            title=dict(font=dict(color="#000000", size=13))
        ),
        yaxis=dict(
            gridcolor="#E2E8F0",
            showgrid=True,
            zerolinecolor="#E2E8F0",
            tickfont=dict(color="#000000", size=12),
            title=dict(font=dict(color="#000000", size=13))
        ),
        margin=dict(l=50, r=40, t=50, b=50),
        legend=dict(
            bgcolor='rgba(255,255,255,0.95)',
            bordercolor='#CBD5E1',
            borderwidth=1.5,
            font=dict(size=12, color='#000000')
        ),
        hoverlabel=dict(
            bgcolor='#002B49',
            font_size=13,
            font_family="Inter",
            font_color="#FFFFFF"
        )
    )


# ─── Data Loading (cached) ───────────────────────────────────────────────────
@st.cache_data
def load_consumption_data():
    from data_preprocessing import load_consumption_data as _load
    return _load()


@st.cache_data
def load_pipeline_data():
    from data_preprocessing import load_pipeline_data as _load
    return _load()


@st.cache_resource
def load_consumption_results():
    path = os.path.join(MODELS_DIR, 'consumption_results.pkl')
    if os.path.exists(path):
        return joblib.load(path)
    return None


@st.cache_resource
def load_pipeline_results():
    path = os.path.join(MODELS_DIR, 'pipeline_results.pkl')
    if os.path.exists(path):
        return joblib.load(path)
    return None


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=180)
    
    st.markdown(
        """
        <div style='margin-bottom: 1rem;'>
            <h2 style='color:#002B49; margin:0; font-size:1.4rem; font-weight:800;'>IndianOil</h2>
            <p style='color:#FF6600; margin:0; font-weight:800; font-size:0.88rem; letter-spacing:0.3px;'>The Energy of India</p>
            <p style='color:#002B49; margin:0; font-weight:700; font-size:0.78rem;'>Pehle Indian Phir Oil</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown("---")

    page = st.radio(
        "📌 Navigation Menu",
        [
            "🏠 Dashboard Overview",
            "📊 Exploratory Data Analysis",
            "🔮 Consumption Forecasting",
            "⚙️ Pipeline Prediction",
            "📍 5km Sectional Risk",
            "📈 Model Comparison"
        ],
        index=0
    )

    st.markdown("---")
    st.markdown(
        """
        <div style='text-align:center; padding:0.8rem; background:rgba(255,102,0,0.08); border-radius:12px; border:1px solid rgba(255,102,0,0.2);'>
            <span style='color:#FF6600; font-weight:800; font-size:0.85rem;'>Indian Oil Corporation Ltd.</span><br>
            <span style='color:#002B49; font-weight:800; font-size:0.78rem;'>Pehle Indian Phir Oil</span><br>
            <span style='color:#475569; font-size:0.72rem; font-weight:600;'>The Energy of India — Analytics</span>
        </div>
        """,
        unsafe_allow_html=True
    )


def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            ext = os.path.splitext(image_path)[1].lower().replace('.', '')
            mime = "image/webp" if ext == "webp" else "image/png"
            b64 = base64.b64encode(img_file.read()).decode('utf-8')
            return f"data:{mime};base64,{b64}"
    return ""


def render_top_banner(title, subtitle, slogan_primary="The Energy of India", slogan_secondary="Pehle Indian Phir Oil"):
    """Render high-impact corporate header banner with unique slogans and fixed top-right logo1.png logo."""
    logo_src = get_base64_image(LOGO_PATH)
    logo_html = f"<img src='{logo_src}' style='height: 55px; width: auto; max-width: 150px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.12);'/>" if logo_src else "⚡ IOCL"

    st.markdown(
        f"""
        <div class='iocl-top-banner' style='display: flex; justify-content: space-between; align-items: center; background: white; padding: 1.2rem 1.8rem; border-radius: 14px; border-left: 6px solid #FF6600; box-shadow: 0 4px 16px rgba(0,43,73,0.06); margin-bottom: 1.5rem;'>
            <div>
                <div class='iocl-banner-title' style='color:#002B49; font-size:1.6rem; font-weight:800;'>
                    {title}
                </div>
                <div style='color:#FF6600; font-size:0.88rem; font-weight:800; margin-top: 4px; letter-spacing: 0.5px;'>
                    IndianOil — {slogan_primary} | {slogan_secondary}
                </div>
                <div style='color:#475569; font-size:0.82rem; font-weight:600; margin-top:2px;'>
                    {subtitle}
                </div>
            </div>
            <div style='display: flex; align-items: center; gap: 1.2rem;'>
                <div style='text-align: right; display: flex; flex-direction: column; align-items: flex-end;'>
                    <div style='background: #FFF0E6; color: #FF6600; padding: 4px 12px; border-radius: 6px; font-weight: 800; font-size: 0.78rem; border: 1px solid rgba(255,102,0,0.3); margin-bottom: 4px; box-shadow: 0 1px 4px rgba(255,102,0,0.1);'>
                        {slogan_primary}
                    </div>
                    <div style='color: #002B49; font-size: 0.75rem; font-weight: 800;'>{slogan_secondary}</div>
                </div>
                {logo_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_kpi_card(title, value, subtext="", icon="🛢️"):
    """Render custom non-truncating styled KPI card."""
    st.markdown(
        f"""
        <div class='kpi-card'>
            <div class='kpi-header'>
                <div class='kpi-icon'>{icon}</div>
                <div class='kpi-title'>{title}</div>
            </div>
            <div class='kpi-value'>{value}</div>
            {f"<div class='kpi-sub'>{subtext}</div>" if subtext else ""}
        </div>
        """,
        unsafe_allow_html=True
    )


# ─── IOCL GIS Pipelines Dataset ───────────────────────────────────────────────
# ─── IOCL GIS Pipelines Dataset (Real Inland Ground Routes) ───────────────────
IOCL_PIPELINES_DATA = [
    # Paradip-Haldia-Barauni-Kanpur Pipeline (PHBKPL) - Real Inland Ground Route
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Paradip Crude Import Terminal", "Lat": 20.316, "Lon": 86.610, "Condition": "Normal", "Pressure": 64.2, "Corrosion": 0.08, "Thickness_Loss": 0.4, "Material": "Carbon Steel", "Capacity": "15 MMTPA", "IsNode": True},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Bhadrak Pumping Station", "Lat": 21.057, "Lon": 86.496, "Condition": "Normal", "Pressure": 70.1, "Corrosion": 0.12, "Thickness_Loss": 0.5, "Material": "Carbon Steel", "Capacity": "15 MMTPA", "IsNode": False},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Balasore Booster Station", "Lat": 21.493, "Lon": 86.923, "Condition": "Normal", "Pressure": 74.5, "Corrosion": 0.15, "Thickness_Loss": 0.7, "Material": "Carbon Steel", "Capacity": "15 MMTPA", "IsNode": False},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Kharagpur Pipeline Junction", "Lat": 22.330, "Lon": 87.320, "Condition": "Normal", "Pressure": 76.0, "Corrosion": 0.18, "Thickness_Loss": 0.9, "Material": "Carbon Steel", "Capacity": "15 MMTPA", "IsNode": False},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Haldia Refinery Terminal", "Lat": 22.062, "Lon": 88.086, "Condition": "Moderate", "Pressure": 78.5, "Corrosion": 0.24, "Thickness_Loss": 1.2, "Material": "Carbon Steel", "Capacity": "8 MMTPA", "IsNode": True},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Midnapore Station", "Lat": 22.424, "Lon": 87.319, "Condition": "Normal", "Pressure": 80.0, "Corrosion": 0.20, "Thickness_Loss": 1.0, "Material": "Carbon Steel", "Capacity": "6 MMTPA", "IsNode": False},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Asansol Repeater", "Lat": 23.688, "Lon": 86.966, "Condition": "Normal", "Pressure": 84.2, "Corrosion": 0.28, "Thickness_Loss": 1.5, "Material": "Carbon Steel", "Capacity": "6 MMTPA", "IsNode": False},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Barauni Refinery Junction", "Lat": 25.471, "Lon": 85.961, "Condition": "Critical", "Pressure": 92.1, "Corrosion": 0.45, "Thickness_Loss": 2.8, "Material": "Carbon Steel", "Capacity": "6 MMTPA", "IsNode": True},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Patna Terminal", "Lat": 25.594, "Lon": 85.137, "Condition": "Normal", "Pressure": 58.0, "Corrosion": 0.11, "Thickness_Loss": 0.5, "Material": "Stainless Steel", "Capacity": "3 MMTPA", "IsNode": True},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Varanasi Station", "Lat": 25.317, "Lon": 82.973, "Condition": "Normal", "Pressure": 72.0, "Corrosion": 0.30, "Thickness_Loss": 1.8, "Material": "Carbon Steel", "Capacity": "4 MMTPA", "IsNode": False},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Prayagraj Station", "Lat": 25.435, "Lon": 81.846, "Condition": "Normal", "Pressure": 80.5, "Corrosion": 0.38, "Thickness_Loss": 2.2, "Material": "Carbon Steel", "Capacity": "4 MMTPA", "IsNode": False},
    {"Network": "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)", "Station": "Kanpur Dispatch Depot", "Lat": 26.449, "Lon": 80.331, "Condition": "Critical", "Pressure": 88.4, "Corrosion": 0.52, "Thickness_Loss": 3.1, "Material": "Carbon Steel", "Capacity": "4 MMTPA", "IsNode": True},

    # Salaya-Mathura Pipeline (SMPL) - Real Inland Ground Route
    {"Network": "Salaya-Mathura (SMPL)", "Station": "Salaya Offshore Terminal", "Lat": 22.314, "Lon": 69.601, "Condition": "Normal", "Pressure": 71.0, "Corrosion": 0.14, "Thickness_Loss": 0.6, "Material": "Carbon Steel", "Capacity": "25 MMTPA", "IsNode": True},
    {"Network": "Salaya-Mathura (SMPL)", "Station": "Rajkot Station", "Lat": 22.303, "Lon": 70.802, "Condition": "Normal", "Pressure": 82.0, "Corrosion": 0.25, "Thickness_Loss": 1.1, "Material": "Carbon Steel", "Capacity": "25 MMTPA", "IsNode": False},
    {"Network": "Salaya-Mathura (SMPL)", "Station": "Viramgam Pumping Station", "Lat": 23.120, "Lon": 72.031, "Condition": "Critical", "Pressure": 96.5, "Corrosion": 0.48, "Thickness_Loss": 2.9, "Material": "Carbon Steel", "Capacity": "25 MMTPA", "IsNode": True},
    {"Network": "Salaya-Mathura (SMPL)", "Station": "Palanpur Station", "Lat": 24.172, "Lon": 72.438, "Condition": "Normal", "Pressure": 88.0, "Corrosion": 0.22, "Thickness_Loss": 1.2, "Material": "Carbon Steel", "Capacity": "21 MMTPA", "IsNode": False},
    {"Network": "Salaya-Mathura (SMPL)", "Station": "Chittorgarh Repeater Station", "Lat": 24.888, "Lon": 74.626, "Condition": "Moderate", "Pressure": 76.2, "Corrosion": 0.28, "Thickness_Loss": 1.5, "Material": "Carbon Steel", "Capacity": "21 MMTPA", "IsNode": True},
    {"Network": "Salaya-Mathura (SMPL)", "Station": "Bharatpur Station", "Lat": 27.217, "Lon": 77.489, "Condition": "Normal", "Pressure": 82.1, "Corrosion": 0.32, "Thickness_Loss": 1.9, "Material": "Carbon Steel", "Capacity": "15 MMTPA", "IsNode": False},
    {"Network": "Salaya-Mathura (SMPL)", "Station": "Mathura Refinery Terminal", "Lat": 27.492, "Lon": 77.673, "Condition": "Critical", "Pressure": 89.0, "Corrosion": 0.41, "Thickness_Loss": 2.6, "Material": "Carbon Steel", "Capacity": "15 MMTPA", "IsNode": True},

    # Koyali-Sanganer Pipeline (KSPL) - Real Inland Ground Route
    {"Network": "Koyali-Sanganer (KSPL)", "Station": "Koyali Refinery (Vadodara)", "Lat": 22.372, "Lon": 73.153, "Condition": "Normal", "Pressure": 62.4, "Corrosion": 0.09, "Thickness_Loss": 0.3, "Material": "Stainless Steel", "Capacity": "1370 TMTPA", "IsNode": True},
    {"Network": "Koyali-Sanganer (KSPL)", "Station": "Ahmedabad Station", "Lat": 23.022, "Lon": 72.571, "Condition": "Normal", "Pressure": 70.0, "Corrosion": 0.15, "Thickness_Loss": 0.7, "Material": "Carbon Steel", "Capacity": "1370 TMTPA", "IsNode": False},
    {"Network": "Koyali-Sanganer (KSPL)", "Station": "Udaipur Station", "Lat": 24.585, "Lon": 73.712, "Condition": "Normal", "Pressure": 76.5, "Corrosion": 0.22, "Thickness_Loss": 1.1, "Material": "Carbon Steel", "Capacity": "1370 TMTPA", "IsNode": False},
    {"Network": "Koyali-Sanganer (KSPL)", "Station": "Pali Booster Station", "Lat": 25.771, "Lon": 73.323, "Condition": "Moderate", "Pressure": 80.1, "Corrosion": 0.31, "Thickness_Loss": 1.6, "Material": "Carbon Steel", "Capacity": "1370 TMTPA", "IsNode": True},
    {"Network": "Koyali-Sanganer (KSPL)", "Station": "Ajmer Terminal", "Lat": 26.449, "Lon": 74.639, "Condition": "Normal", "Pressure": 54.0, "Corrosion": 0.12, "Thickness_Loss": 0.5, "Material": "Carbon Steel", "Capacity": "1000 TMTPA", "IsNode": True},
    {"Network": "Koyali-Sanganer (KSPL)", "Station": "Sanganer (Jaipur) Depot", "Lat": 26.814, "Lon": 75.800, "Condition": "Critical", "Pressure": 87.2, "Corrosion": 0.46, "Thickness_Loss": 2.7, "Material": "Carbon Steel", "Capacity": "1370 TMTPA", "IsNode": True},

    # Mathura-Delhi-Ambala-Jalandhar (MDJP) - Real Inland Ground Route
    {"Network": "Mathura-Delhi-Jalandhar (MDJP)", "Station": "Mathura Refinery Terminal", "Lat": 27.492, "Lon": 77.673, "Condition": "Critical", "Pressure": 89.0, "Corrosion": 0.41, "Thickness_Loss": 2.6, "Material": "Carbon Steel", "Capacity": "15 MMTPA", "IsNode": False},
    {"Network": "Mathura-Delhi-Jalandhar (MDJP)", "Station": "Delhi Bijwasan Terminal", "Lat": 28.613, "Lon": 77.209, "Condition": "Normal", "Pressure": 60.5, "Corrosion": 0.10, "Thickness_Loss": 0.4, "Material": "Carbon Steel", "Capacity": "3700 TMTPA", "IsNode": True},
    {"Network": "Mathura-Delhi-Jalandhar (MDJP)", "Station": "Sonipat Station", "Lat": 28.993, "Lon": 77.015, "Condition": "Normal", "Pressure": 68.0, "Corrosion": 0.18, "Thickness_Loss": 0.8, "Material": "Carbon Steel", "Capacity": "15 MMTPA", "IsNode": False},
    {"Network": "Mathura-Delhi-Jalandhar (MDJP)", "Station": "Panipat Refinery Depot", "Lat": 29.390, "Lon": 76.963, "Condition": "Moderate", "Pressure": 75.8, "Corrosion": 0.26, "Thickness_Loss": 1.4, "Material": "Carbon Steel", "Capacity": "15 MMTPA", "IsNode": True},
    {"Network": "Mathura-Delhi-Jalandhar (MDJP)", "Station": "Karnal Station", "Lat": 29.685, "Lon": 76.990, "Condition": "Normal", "Pressure": 62.0, "Corrosion": 0.12, "Thickness_Loss": 0.6, "Material": "Carbon Steel", "Capacity": "2200 TMTPA", "IsNode": False},
    {"Network": "Mathura-Delhi-Jalandhar (MDJP)", "Station": "Ambala Station", "Lat": 30.378, "Lon": 76.782, "Condition": "Normal", "Pressure": 51.2, "Corrosion": 0.08, "Thickness_Loss": 0.3, "Material": "Stainless Steel", "Capacity": "2200 TMTPA", "IsNode": True},
    {"Network": "Mathura-Delhi-Jalandhar (MDJP)", "Station": "Ludhiana Station", "Lat": 30.900, "Lon": 75.857, "Condition": "Normal", "Pressure": 78.0, "Corrosion": 0.35, "Thickness_Loss": 2.1, "Material": "Carbon Steel", "Capacity": "2200 TMTPA", "IsNode": False},
    {"Network": "Mathura-Delhi-Jalandhar (MDJP)", "Station": "Jalandhar Depot", "Lat": 31.326, "Lon": 75.576, "Condition": "Critical", "Pressure": 90.4, "Corrosion": 0.49, "Thickness_Loss": 3.0, "Material": "Carbon Steel", "Capacity": "2200 TMTPA", "IsNode": True},

    # Chennai-Trichy-Madurai (CTMPL) - Real Inland Ground Route
    {"Network": "Chennai-Trichy-Madurai (CTMPL)", "Station": "Chennai CPCL Terminal", "Lat": 13.082, "Lon": 80.270, "Condition": "Normal", "Pressure": 65.0, "Corrosion": 0.11, "Thickness_Loss": 0.5, "Material": "Carbon Steel", "Capacity": "2300 TMTPA", "IsNode": True},
    {"Network": "Chennai-Trichy-Madurai (CTMPL)", "Station": "Villupuram Station", "Lat": 11.940, "Lon": 79.497, "Condition": "Normal", "Pressure": 71.0, "Corrosion": 0.18, "Thickness_Loss": 0.9, "Material": "Carbon Steel", "Capacity": "2300 TMTPA", "IsNode": False},
    {"Network": "Chennai-Trichy-Madurai (CTMPL)", "Station": "Trichy Pumping Station", "Lat": 10.790, "Lon": 78.704, "Condition": "Moderate", "Pressure": 77.4, "Corrosion": 0.27, "Thickness_Loss": 1.3, "Material": "Carbon Steel", "Capacity": "2300 TMTPA", "IsNode": True},
    {"Network": "Chennai-Trichy-Madurai (CTMPL)", "Station": "Dindigul Station", "Lat": 10.367, "Lon": 77.980, "Condition": "Normal", "Pressure": 68.0, "Corrosion": 0.15, "Thickness_Loss": 0.7, "Material": "Carbon Steel", "Capacity": "2300 TMTPA", "IsNode": False},
    {"Network": "Chennai-Trichy-Madurai (CTMPL)", "Station": "Madurai Terminal", "Lat": 9.925, "Lon": 78.119, "Condition": "Normal", "Pressure": 58.2, "Corrosion": 0.13, "Thickness_Loss": 0.6, "Material": "HDPE", "Capacity": "2300 TMTPA", "IsNode": True},

    # Barauni-Guwahati (BGPL) - Real Inland Ground Route
    {"Network": "Barauni-Guwahati (BGPL)", "Station": "Barauni Refinery Junction", "Lat": 25.471, "Lon": 85.961, "Condition": "Critical", "Pressure": 92.1, "Corrosion": 0.45, "Thickness_Loss": 2.8, "Material": "Carbon Steel", "Capacity": "6 MMTPA", "IsNode": False},
    {"Network": "Barauni-Guwahati (BGPL)", "Station": "Katihar Station", "Lat": 25.554, "Lon": 87.572, "Condition": "Normal", "Pressure": 80.0, "Corrosion": 0.25, "Thickness_Loss": 1.4, "Material": "Carbon Steel", "Capacity": "1800 TMTPA", "IsNode": False},
    {"Network": "Barauni-Guwahati (BGPL)", "Station": "Siliguri Junction", "Lat": 26.727, "Lon": 88.431, "Condition": "Critical", "Pressure": 94.0, "Corrosion": 0.55, "Thickness_Loss": 3.4, "Material": "Carbon Steel", "Capacity": "1800 TMTPA", "IsNode": True},
    {"Network": "Barauni-Guwahati (BGPL)", "Station": "Bongaigaon Refinery", "Lat": 26.474, "Lon": 90.563, "Condition": "Normal", "Pressure": 75.0, "Corrosion": 0.18, "Thickness_Loss": 0.9, "Material": "Carbon Steel", "Capacity": "1000 TMTPA", "IsNode": False},
    {"Network": "Barauni-Guwahati (BGPL)", "Station": "Guwahati Refinery Terminal", "Lat": 26.144, "Lon": 91.736, "Condition": "Normal", "Pressure": 61.0, "Corrosion": 0.10, "Thickness_Loss": 0.4, "Material": "Stainless Steel", "Capacity": "1000 TMTPA", "IsNode": True},
]


def render_iocl_gis_map():
    """Render interactive Indian Oil Pipeline GIS Map with 5km Color-Coded Micro-Segments."""
    st.markdown("### 🗺️ Indian Oil Corporation Limited — National Pipeline GIS Network")
    st.markdown("Real-time geographic monitoring of Indian Oil's 17,000+ km strategic pipeline network with **5 km micro-segment failure color coding**.")

    df_map = pd.DataFrame(IOCL_PIPELINES_DATA)
    db_sections = pipeline_db.load_all_sections()

    # Filter controls
    c1, c2 = st.columns(2)
    with c1:
        net_filter = st.selectbox("🌐 Select Pipeline Network System", ["All Networks"] + list(PIPELINES_CONFIG.keys()))
    with c2:
        cond_filter = st.selectbox("🚦 Filter 5km Micro-Segment Condition", ["All Statuses", "Critical Only (🔴)", "Moderate Only (🟠)", "Normal Only (🟢)"])

    filtered_db = db_sections.copy()
    if net_filter != "All Networks":
        filtered_db = filtered_db[filtered_db["network"] == net_filter]
        df_map = df_map[df_map["Network"] == net_filter]

    if "Critical" in cond_filter:
        filtered_db = filtered_db[filtered_db["predicted_condition"] == "Critical"]
        df_map = df_map[df_map["Condition"] == "Critical"]
    elif "Moderate" in cond_filter:
        filtered_db = filtered_db[filtered_db["predicted_condition"] == "Moderate"]
        df_map = df_map[df_map["Condition"] == "Moderate"]
    elif "Normal" in cond_filter:
        filtered_db = filtered_db[filtered_db["predicted_condition"] == "Normal"]
        df_map = df_map[df_map["Condition"] == "Normal"]

    # Top stats
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        render_kpi_card("Total 5km Micro-Segments", f"{len(filtered_db)}", "5 km Resolution Segments", "📍")
    with sc2:
        crit_count = (filtered_db["predicted_condition"] == "Critical").sum()
        render_kpi_card("Critical 5km Segments", f"{crit_count}", "Action Required (Red)", "🔴")
    with sc3:
        mod_count = (filtered_db["predicted_condition"] == "Moderate").sum()
        render_kpi_card("Moderate Watch Segments", f"{mod_count}", "Inspection Scheduled (Orange)", "🟠")
    with sc4:
        norm_count = (filtered_db["predicted_condition"] == "Normal").sum()
        render_kpi_card("Safe Normal Segments", f"{norm_count}", "Normal Status (Green)", "🟢")

    st.markdown("---")

    # Build Map with OpenStreetMap Basemap Tiles
    fig = go.Figure()
    color_by_cond = {"Critical": "#EF4444", "Moderate": "#FF6600", "Normal": "#10B981"}

    # 1. Draw Color-Coded Pipeline Segments (Green, Orange, Red)
    cond_name_map = {"Normal": "Normal (Safe)", "Moderate": "Moderate Watch", "Critical": "Critical Failure"}
    for cond in ["Normal", "Moderate", "Critical"]:
        cond_sec = filtered_db[filtered_db["predicted_condition"] == cond]
        if len(cond_sec) > 0:
            lons = []
            lats = []
            hover_texts = []

            cond_html_map = {
                "Normal": "<span style='color:#10B981; font-weight:bold;'>🟢 Normal (Safe)</span>",
                "Moderate": "<span style='color:#FF6600; font-weight:bold;'>🟠 Moderate Watch</span>",
                "Critical": "<span style='color:#EF4444; font-weight:bold;'>🔴 Critical Failure</span>"
            }

            for _, row in cond_sec.iterrows():
                lons.extend([row['start_lon'], row['end_lon'], None])
                lats.extend([row['start_lat'], row['end_lat'], None])
                c_html = cond_html_map.get(row['predicted_condition'], row['predicted_condition'])
                htext = (
                    f"<b>{row['network']}</b><br>"
                    f"📏 Chainage: <b>{row['chainage']}</b><br>"
                    f"📍 Location: <b>{row['landmark']}</b><br>"
                    f"🚦 Status: {c_html}<br>"
                    f"⚡ Pressure: <b>{row['pressure_bar']} Bar</b> | Corrosion: <b>{row['corrosion_rate_mm_yr']} mm/yr</b>"
                )
                hover_texts.extend([htext, htext, ""])

            fig.add_trace(go.Scattermapbox(
                lon=lons,
                lat=lats,
                mode='lines',
                line=dict(width=5.5, color=color_by_cond[cond]),
                name=cond_name_map[cond],
                hovertext=hover_texts,
                hoverinfo='text'
            ))

    # 2. Draw Main Station Nodes in Crisp Black Color (#000000)
    sub_df = df_map[df_map.get("IsNode", True) == True]
    if len(sub_df) > 0:
        fig.add_trace(go.Scattermapbox(
            lon=sub_df['Lon'],
            lat=sub_df['Lat'],
            mode='markers+text',
            marker=dict(
                size=14,
                color='#000000',
                opacity=0.95
            ),
            text=sub_df['Station'],
            textposition="top right",
            name="Station Nodes",
            hovertext=[
                f"<b>{row['Station']} Node</b><br>"
                f"Network: {row['Network']}<br>"
                f"Condition: <b>{row['Condition']}</b><br>"
                f"Pressure: {row['Pressure']} Bar<br>"
                f"Corrosion: {row['Corrosion']} mm/yr"
                for _, row in sub_df.iterrows()
            ],
            hoverinfo='text'
        ))

    fig.update_layout(
        title=dict(
            text="<b>Indian Oil Strategic Pipeline Network & 5km Color-Coded Risk Map</b>",
            font=dict(size=18, color='#000000', family='Inter')
        ),
        mapbox=dict(
            style="open-street-map",
            center=dict(lat=21.8, lon=80.0),
            zoom=4.4
        ),
        hoverlabel=dict(
            bgcolor="rgba(255, 255, 255, 0.98)",
            font_size=13,
            font_family="Inter, sans-serif",
            font_color="#000000",
            bordercolor="#FF6600"
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=0.01,
            font=dict(size=11, color='#000000', family='Inter'),
            bgcolor='rgba(255, 255, 255, 0.95)',
            bordercolor='#CBD5E1',
            borderwidth=1.5
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        height=720,
        paper_bgcolor='#FFFFFF',
        font=dict(color='#000000', family='Inter')
    )

    st.plotly_chart(fig, use_container_width=True)

    # Station Details Table
    st.markdown("### 📋 Station Maintenance & Telemetry Log")
    table_df = df_map[['Station', 'Network', 'Condition', 'Pressure', 'Corrosion', 'Material', 'Capacity']]
    st.dataframe(table_df, use_container_width=True, hide_index=True)


# ─── 5km Pipeline Section Data Generator & Dashboard ───────────────────────────
PIPELINES_CONFIG = {
    "Paradip-Haldia-Barauni-Kanpur Pipeline (1100 km)": {"length_km": 1100, "start": "Paradip", "end": "Kanpur", "material": "Carbon Steel", "capacity": "15 MMTPA"},
    "Salaya-Mathura Pipeline (1200 km)": {"length_km": 1200, "start": "Salaya", "end": "Mathura", "material": "Carbon Steel", "capacity": "25 MMTPA"},
    "Koyali-Sanganer Pipeline (1050 km)": {"length_km": 1050, "start": "Koyali", "end": "Sanganer", "material": "Carbon Steel", "capacity": "1370 TMTPA"},
    "Mathura-Delhi-Jalandhar Pipeline (550 km)": {"length_km": 550, "start": "Mathura", "end": "Jalandhar", "material": "Carbon Steel", "capacity": "3700 TMTPA"},
    "Chennai-Trichy-Madurai Pipeline (680 km)": {"length_km": 680, "start": "Chennai", "end": "Madurai", "material": "Carbon Steel", "capacity": "2300 TMTPA"},
    "Barauni-Guwahati Pipeline (900 km)": {"length_km": 900, "start": "Barauni", "end": "Guwahati", "material": "Carbon Steel", "capacity": "1800 TMTPA"}
}


@st.cache_data
def generate_5km_sectional_data(pipeline_name, section_size_km=5):
    """Generate high-resolution 5km micro-sectional telemetry & failure predictions for a pipeline."""
    cfg = PIPELINES_CONFIG.get(pipeline_name, PIPELINES_CONFIG["Paradip-Haldia Pipeline (700 km)"])
    total_km = cfg["length_km"]
    num_sections = total_km // section_size_km

    np.random.seed(sum(ord(c) for c in pipeline_name))

    sections = []
    for i in range(num_sections):
        start_km = i * section_size_km
        end_km = (i + 1) * section_size_km
        chainage_str = f"{start_km} - {end_km} km"

        # Synthetic realistic sensor telemetry along chainage
        is_high_risk_zone = (i in [4, 5, 22, 23, 45, 46, 78, 79, 110, 111, 135, 136])
        is_mod_risk_zone = (i in [10, 11, 35, 36, 60, 61, 95, 96, 125])

        if is_high_risk_zone:
            corrosion = float(np.random.uniform(0.42, 0.65))
            thickness_loss = float(np.random.uniform(2.5, 4.2))
            pressure = float(np.random.uniform(88.0, 98.5))
            soil_resistivity = float(np.random.uniform(8.0, 18.0))
            condition = "Critical"
        elif is_mod_risk_zone:
            corrosion = float(np.random.uniform(0.22, 0.38))
            thickness_loss = float(np.random.uniform(1.2, 2.2))
            pressure = float(np.random.uniform(74.0, 86.0))
            soil_resistivity = float(np.random.uniform(20.0, 45.0))
            condition = "Moderate"
        else:
            corrosion = float(np.random.uniform(0.05, 0.18))
            thickness_loss = float(np.random.uniform(0.2, 1.0))
            pressure = float(np.random.uniform(55.0, 72.0))
            soil_resistivity = float(np.random.uniform(50.0, 120.0))
            condition = "Normal"

        remaining_thickness = round(12.7 - thickness_loss, 2)
        cp_voltage = round(-1 * float(np.random.uniform(850, 1200)), 1)
        pipe_age = int(np.random.randint(8, 28))

        landmark = f"Section {i+1} ({start_km}-{end_km} km)"
        if start_km == 0:
            landmark = f"🚩 {cfg['start']} Terminal Exit (0-{section_size_km} km)"
        elif end_km == total_km:
            landmark = f"🏁 {cfg['end']} Terminal Entrance ({start_km}-{end_km} km)"
        elif is_high_risk_zone:
            landmark = f"⚠️ River/Marsh Crossing Zone ({start_km}-{end_km} km)"

        sections.append({
            "Section_ID": f"SEC-{i+1:03d}",
            "Chainage": chainage_str,
            "Start_KM": start_km,
            "End_KM": end_km,
            "Landmark": landmark,
            "Condition": condition,
            "Corrosion_Rate_mm_yr": round(corrosion, 3),
            "Thickness_Loss_mm": round(thickness_loss, 2),
            "Remaining_Thickness_mm": remaining_thickness,
            "Pressure_Bar": round(pressure, 1),
            "Soil_Resistivity_ohmm": round(soil_resistivity, 1),
            "CP_Voltage_mV": cp_voltage,
            "Pipe_Age_Yrs": pipe_age
        })

    return pd.DataFrame(sections)


def render_5km_sectional_dashboard():
    """Render high-resolution 5km Micro-Sectional Pipeline Risk Analyzer dashboard with live DB & ML Telemetry Editor."""
    st.markdown("### 📍 5 km Micro-Sectional Pipeline Risk Analyzer & Live Telemetry Editor")
    st.markdown("High-resolution failure prediction and telemetry diagnostics backed by persistent database storage.")

    pipe_names = list(PIPELINES_CONFIG.keys())
    c1, c2 = st.columns([2, 1])
    with c1:
        sel_pipe = st.selectbox("🛢️ Select Pipeline Network", pipe_names, key="sec_pipe_sel")
    with c2:
        sec_size = st.select_slider("📏 Micro-Section Resolution", options=[5, 10, 25, 50], value=5)

    df_sec_db = pipeline_db.load_all_sections(sel_pipe)
    total_sections = len(df_sec_db)
    total_km = df_sec_db['end_km'].max()

    # KPI Summary Cards
    sc1, sc2, sc3, sc4 = st.columns(4)
    crit_cnt = (df_sec_db['predicted_condition'] == 'Critical').sum()
    mod_cnt = (df_sec_db['predicted_condition'] == 'Moderate').sum()
    norm_cnt = (df_sec_db['predicted_condition'] == 'Normal').sum()

    with sc1:
        render_kpi_card("Total Pipeline Length", f"{total_km} km", f"{total_sections} Micro-Sections ({sec_size}km each)", "📏")
    with sc2:
        render_kpi_card("Critical 5km Sections", f"{crit_cnt}", f"{crit_cnt/total_sections*100:.1f}% High Failure Risk", "🔴")
    with sc3:
        render_kpi_card("Moderate Watch Sections", f"{mod_cnt}", f"{mod_cnt/total_sections*100:.1f}% Maintenance Scheduled", "🟠")
    with sc4:
        render_kpi_card("Safe Normal Sections", f"{norm_cnt}", f"{norm_cnt/total_sections*100:.1f}% Safe Parameters", "🟢")

    st.markdown("---")

    # ─── Live Telemetry Editor & ML Re-Prediction Panel ─────────────────────────
    st.markdown("### ✏️ Edit 5 km Section Telemetry & Live ML Re-Prediction")
    st.markdown("Select any 5 km micro-section along the pipeline, edit its sensor telemetry parameters below, and click **Run ML Re-Prediction** to update database predictions and GIS map segment line colors in real-time.")

    st.markdown("<div style='background: white; padding: 1.5rem; border-radius: 12px; border: 1.5px solid #E2E8F0; margin-bottom: 1.5rem;'>", unsafe_allow_html=True)
    
    col_sec_sel, col_status = st.columns([2, 1])
    with col_sec_sel:
        edit_uid = st.selectbox(
            "🛢️ Select 5 km Micro-Section to Edit Parameters:",
            df_sec_db['section_uid'] + " — " + df_sec_db['chainage'] + " (" + df_sec_db['landmark'] + ")",
            key="section_edit_picker"
        )
        selected_uid = edit_uid.split(" — ")[0]
        sec_row = df_sec_db[df_sec_db['section_uid'] == selected_uid].iloc[0]

    with col_status:
        curr_cond = sec_row['predicted_condition']
        cond_badge = f"🔴 <span style='color:#EF4444; font-weight:800;'>CRITICAL</span>" if curr_cond == "Critical" else (f"🟠 <span style='color:#FF6600; font-weight:800;'>MODERATE</span>" if curr_cond == "Moderate" else f"🟢 <span style='color:#10B981; font-weight:800;'>NORMAL</span>")
        st.markdown(f"<div style='background: #F8FAFC; padding: 0.8rem; border-radius: 8px; border: 1px solid #CBD5E1; text-align: center; margin-top: 1.6rem;'>Current Status:<br><b>{cond_badge}</b></div>", unsafe_allow_html=True)

    st.markdown("<h4 style='color:#002B49; margin-top:1rem;'>Adjust Sensor Telemetry Parameters:</h4>", unsafe_allow_html=True)
    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        new_pressure = st.number_input("Operating Pressure (Bar)", min_value=30.0, max_value=120.0, value=float(sec_row['pressure_bar']), step=1.0, key=f"in_press_{selected_uid}")
        new_corrosion = st.number_input("Corrosion Rate (mm/year)", min_value=0.01, max_value=1.50, value=float(sec_row['corrosion_rate_mm_yr']), step=0.02, key=f"in_corr_{selected_uid}")
    with ec2:
        new_thickness_loss = st.number_input("Wall Thickness Loss (mm)", min_value=0.0, max_value=10.0, value=float(sec_row['thickness_loss_mm']), step=0.2, key=f"in_thic_{selected_uid}")
        new_soil_res = st.number_input("Soil Resistivity (ohm-m)", min_value=1.0, max_value=200.0, value=float(sec_row['soil_resistivity_ohmm']), step=5.0, key=f"in_soil_{selected_uid}")
    with ec3:
        new_cp_volts = st.number_input("Cathodic Protection (-mV)", min_value=500.0, max_value=2000.0, value=abs(float(sec_row['cp_voltage_mv'])), step=25.0, key=f"in_cp_{selected_uid}")
        new_age = st.number_input("Pipe Age (Years)", min_value=1, max_value=60, value=int(sec_row['pipe_age_yrs']), step=1, key=f"in_age_{selected_uid}")

    if st.button("🚀 Run ML Model Re-Prediction & Update GIS Map Colors", use_container_width=True, type="primary"):
        updated_cond = pipeline_db.update_section_telemetry(
            selected_uid, new_pressure, new_corrosion, new_thickness_loss, new_soil_res, -1 * new_cp_volts, new_age
        )
        st.success(f"✅ **Section {selected_uid} Telemetry Updated!** ML Model predicted new condition: **{updated_cond}**. Database saved permanently and GIS map segment line colors refreshed.")
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # Linear Health Heatmap Strip (0 to Total KM)
    st.markdown(f"### 🚥 {sel_pipe} — Linear {sec_size} km Section Health Strip (0 to {total_km} km)")
    st.markdown(f"Color-coded failure status across all {total_sections} micro-sections along the pipeline route:")

    cond_color_map = {"Critical": "#EF4444", "Moderate": "#FF6600", "Normal": "#10B981"}
    bar_colors = [cond_color_map[c] for c in df_sec_db['predicted_condition']]

    fig_strip = go.Figure()
    fig_strip.add_trace(go.Bar(
        x=df_sec_db['chainage'],
        y=[1] * len(df_sec_db),
        marker=dict(color=bar_colors),
        hovertemplate="<b>Section:</b> %{x}<br><b>Landmark:</b> %{customdata[0]}<br><b>Condition:</b> %{customdata[1]}<br><b>Corrosion:</b> %{customdata[2]} mm/yr<br><b>Remaining Thickness:</b> %{customdata[3]} mm<extra></extra>",
        customdata=df_sec_db[['landmark', 'predicted_condition', 'corrosion_rate_mm_yr', 'remaining_thickness_mm']]
    ))

    fig_strip.update_layout(
        **load_chart_layout(),
        title=f"Micro-Section Failure Risk Strip ({sec_size} km resolution)",
        height=220,
        showlegend=False
    )
    fig_strip.update_xaxes(title="Pipeline Chainage (km)", showgrid=False)
    fig_strip.update_yaxes(visible=False)
    st.plotly_chart(fig_strip, use_container_width=True)

    # Risk Profile Line Chart (Corrosion & Pressure along Chainage)
    st.markdown("### 📈 Corrosion Rate & Operating Pressure Profile along Chainage")
    fig_profile = make_subplots(specs=[[{"secondary_y": True}]])

    fig_profile.add_trace(go.Scatter(
        x=df_sec_db['start_km'], y=df_sec_db['corrosion_rate_mm_yr'],
        mode='lines+markers', name='Corrosion Rate (mm/yr)',
        line=dict(color='#EF4444', width=2.5),
        marker=dict(size=5)
    ), secondary_y=False)

    fig_profile.add_trace(go.Scatter(
        x=df_sec_db['start_km'], y=df_sec_db['remaining_thickness_mm'],
        mode='lines', name='Remaining Wall Thickness (mm)',
        line=dict(color='#002B49', width=2, dash='dot')
    ), secondary_y=True)

    fig_profile.update_layout(
        **load_chart_layout(),
        title="Sectional Degradation Telemetry along Pipeline Distance (KM)",
        height=400
    )
    fig_profile.update_xaxes(title_text="Distance along Pipeline (KM)")
    fig_profile.update_yaxes(title_text="Corrosion Rate (mm/year)", secondary_y=False)
    fig_profile.update_yaxes(title_text="Remaining Thickness (mm)", secondary_y=True)
    st.plotly_chart(fig_profile, use_container_width=True)

    # Filterable Section Data Table & Work Order Dispatch
    st.markdown("### 📋 5 km Sectional Telemetry Log & Maintenance Dispatch")
    filter_cond = st.radio("Filter Sections by Risk Status:", ["All Sections", "Critical Only (🔴)", "Moderate Only (🟠)", "Normal Only (🟢)"], horizontal=True)

    filtered_df = df_sec_db.copy()
    if "Critical" in filter_cond:
        filtered_df = filtered_df[filtered_df['predicted_condition'] == 'Critical']
    elif "Moderate" in filter_cond:
        filtered_df = filtered_df[filtered_df['predicted_condition'] == 'Moderate']
    elif "Normal" in filter_cond:
        filtered_df = filtered_df[filtered_df['predicted_condition'] == 'Normal']

    display_cols = ['section_id', 'chainage', 'landmark', 'predicted_condition', 'corrosion_rate_mm_yr', 'remaining_thickness_mm', 'pressure_bar', 'soil_resistivity_ohmm', 'cp_voltage_mv', 'pipe_age_yrs']
    col_rename = {'section_id': 'Section ID', 'chainage': 'Chainage', 'landmark': 'Landmark', 'predicted_condition': 'Condition', 'corrosion_rate_mm_yr': 'Corrosion (mm/yr)', 'remaining_thickness_mm': 'Remaining Thickness (mm)', 'pressure_bar': 'Pressure (Bar)', 'soil_resistivity_ohmm': 'Soil Res (ohm-m)', 'cp_voltage_mv': 'CP Voltage (-mV)', 'pipe_age_yrs': 'Pipe Age (Yrs)'}

    st.dataframe(filtered_df[display_cols].rename(columns=col_rename), use_container_width=True, hide_index=True)

    # 1-Click Section Work Order Generator
    if len(filtered_df) > 0:
        st.markdown("#### 🚨 Issue Maintenance Order for 5 km Section")
        selected_sec_id = st.selectbox("Select 5 km Section for Action Order:", filtered_df['section_id'] + " — " + filtered_df['landmark'] + " (" + filtered_df['predicted_condition'] + ")")
        sec_row_id = selected_sec_id.split(" — ")[0]
        sec_detail = df_sec_db[df_sec_db['section_id'] == sec_row_id].iloc[0]

        if sec_detail['predicted_condition'] == 'Critical':
            st.error(f"🔴 **CRITICAL MAINTENANCE ALERT for {sec_detail['section_id']} ({sec_detail['chainage']})**\n\n- **Location**: {sec_detail['landmark']}\n- **Corrosion Rate**: {sec_detail['corrosion_rate_mm_yr']} mm/yr (Severe)\n- **Remaining Thickness**: {sec_detail['remaining_thickness_mm']} mm\n- **Recommended Field Action**: Immediate Ultrasonic Intelligent Pigging Inspection & Sleeve Patching within 14 Days.")
            if st.button(f"⚡ Issue Emergency Maintenance Dispatch Order for {sec_detail['section_id']}"):
                st.success(f"✅ Emergency Maintenance Dispatch Ticket #IOCL-MNT-{sec_detail['section_id']}-2026 dispatched to Regional Pipeline Engineering Hub!")
        elif sec_detail['predicted_condition'] == 'Moderate':
            st.warning(f"🟠 **MODERATE WATCH ALERT for {sec_detail['section_id']} ({sec_detail['chainage']})**\n\n- **Location**: {sec_detail['landmark']}\n- **Corrosion Rate**: {sec_detail['corrosion_rate_mm_yr']} mm/yr\n- **Recommended Action**: Schedule Cathodic Protection System Calibration within 45 Days.")
        else:
            st.success(f"🟢 **NORMAL SAFE OPERATING STATUS for {sec_detail['section_id']} ({sec_detail['chainage']})**\n\n- All telemetry parameters within safe operating thresholds.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: DASHBOARD OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard Overview":
    render_top_banner(
        "Petroleum Sector Analytics Dashboard",
        "Consumption Trend Forecasting & Pipeline Predictive Maintenance System"
    )

    # Load data
    cons_df = load_consumption_data()
    pipe_df = load_pipeline_data()

    # KPI Row 1
    c1, c2, c3, c4 = st.columns(4)
    avg_qty = cons_df['Quantity'].mean()
    critical_pct = (pipe_df['Condition'] == 'Critical').mean() * 100
    normal_pct = (pipe_df['Condition'] == 'Normal').mean() * 100
    total_materials = pipe_df['Material'].nunique()

    with c1:
        render_kpi_card("Petroleum Products", f"{cons_df['Product'].nunique()}", "Active Product Types", "🛢️")
    with c2:
        render_kpi_card("Consumption Records", f"{len(cons_df):,}", "Monthly Historical Data", "📊")
    with c3:
        render_kpi_card("Pipeline Sensor Records", f"{len(pipe_df):,}", "Equipment Inspections", "⚙️")
    with c4:
        render_kpi_card("Year Range", f"{cons_df['Year'].min()}–{cons_df['Year'].max()}", "Historical Coverage", "📅")

    st.markdown("")

    # KPI Row 2
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_kpi_card("Avg Monthly Consumption", f"{avg_qty:,.1f} KMT", "000 Metric Tonnes / Mo", "📦")
    with c6:
        render_kpi_card("Critical Failure Risk", f"{critical_pct:.1f}%", f"{int((pipe_df['Condition']=='Critical').sum())} Pipelines Need Service", "🔴")
    with c7:
        render_kpi_card("Normal Status Pipelines", f"{normal_pct:.1f}%", f"{int((pipe_df['Condition']=='Normal').sum())} Optimal Condition", "🟢")
    with c8:
        render_kpi_card("Pipeline Materials", f"{total_materials}", "Carbon Steel, Stainless, PVC...", "🔧")

    st.markdown("---")

    # Charts Row
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📈 Consumption by Product (Latest Year)")
        latest_year = cons_df['Year'].max()
        yearly = cons_df[cons_df['Year'] == latest_year].groupby('Product')['Quantity'].sum().reset_index()
        yearly = yearly.sort_values('Quantity', ascending=True)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=yearly['Product'], x=yearly['Quantity'],
            orientation='h',
            marker=dict(
                color=yearly['Quantity'],
                colorscale=[[0, '#002B49'], [0.5, '#FF6600'], [1, '#FF8533']],
                line=dict(width=0)
            ),
            text=[f"{v:,.0f}" for v in yearly['Quantity']],
            textposition='outside',
            textfont=dict(size=12, color='#000000')
        ))
        fig.update_layout(
            **load_chart_layout(),
            title=f"Total Consumption by Product ({latest_year})",
            height=450,
            xaxis_title="Quantity (000 Metric Tonnes)",
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### ⚙️ Pipeline Condition Distribution")
        cond_counts = pipe_df['Condition'].value_counts().reset_index()
        cond_counts.columns = ['Condition', 'Count']

        colors_map = {'Normal': '#10B981', 'Moderate': '#FF6600', 'Critical': '#EF4444'}
        fig = go.Figure()
        fig.add_trace(go.Pie(
            labels=cond_counts['Condition'],
            values=cond_counts['Count'],
            hole=0.55,
            marker=dict(colors=[colors_map.get(c, '#002B49') for c in cond_counts['Condition']]),
            textinfo='label+percent',
            textfont=dict(size=14, color='white'),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Percent: %{percent}<extra></extra>"
        ))
        fig.update_layout(
            **load_chart_layout(),
            title="Pipeline Condition Distribution",
            height=450,
            showlegend=True,
            annotations=[dict(
                text=f"<b>{len(pipe_df)}</b><br>Total",
                x=0.5, y=0.5, font_size=18, showarrow=False,
                font_color='#002B49'
            )]
        )
        st.plotly_chart(fig, use_container_width=True)

    # Year-wise total consumption trend
    st.markdown("### 📊 Year-wise Total Petroleum Consumption Trend")
    yearly_total = cons_df.groupby('Year')['Quantity'].sum().reset_index()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=yearly_total['Year'], y=yearly_total['Quantity'],
        mode='lines+markers',
        line=dict(color='#FF6600', width=3, shape='spline'),
        marker=dict(size=10, color='#002B49', line=dict(width=2, color='#FF6600')),
        fill='tozeroy',
        fillcolor='rgba(255, 102, 0, 0.1)',
        name='Total Consumption'
    ))
    fig.update_layout(
        **load_chart_layout(),
        title="Total Petroleum Consumption by Year",
        height=400,
        xaxis_title="Year",
        yaxis_title="Total Quantity (000 MT)"
    )
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: EXPLORATORY DATA ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Exploratory Data Analysis":
    render_top_banner(
        "Exploratory Data Analysis",
        "Historical Petroleum Consumption & Sensor Telemetry Insights",
        slogan_primary="India Inspired",
        slogan_secondary="Fueling National Growth & Progress"
    )

    tab1, tab2 = st.tabs(["🛢️ Consumption Analysis", "⚙️ Pipeline Analysis"])

    # ─── TAB 1: Consumption EDA ───────────────────────────────────────────────
    with tab1:
        cons_df = load_consumption_data()

        # Product selector
        products = sorted(cons_df['Product'].unique().tolist())
        selected_products = st.multiselect(
            "Select Products to Analyze",
            products,
            default=products[:4]
        )

        if selected_products:
            filtered = cons_df[cons_df['Product'].isin(selected_products)]

            # Trend Lines
            st.markdown("### 📈 Monthly Consumption Trends")
            fig = go.Figure()
            for i, prod in enumerate(selected_products):
                prod_data = filtered[filtered['Product'] == prod].sort_values('Date')
                fig.add_trace(go.Scatter(
                    x=prod_data['Date'], y=prod_data['Quantity'],
                    mode='lines',
                    name=prod,
                    line=dict(color=COLOR_PALETTE[i % len(COLOR_PALETTE)], width=2),
                    hovertemplate=f"<b>{prod}</b><br>Date: %{{x}}<br>Qty: %{{y:,.2f}} KMT<extra></extra>"
                ))
            fig.update_layout(
                **load_chart_layout(),
                title="Monthly Consumption Trend by Product",
                height=500,
                xaxis_title="Date",
                yaxis_title="Quantity (000 Metric Tonnes)"
            )
            st.plotly_chart(fig, use_container_width=True)

            # Seasonal Analysis
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### 🌡️ Seasonal Patterns (Monthly Average)")
                monthly_avg = filtered.groupby(['Month_Num', 'Product'])['Quantity'].mean().reset_index()
                month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

                fig = go.Figure()
                for i, prod in enumerate(selected_products):
                    prod_monthly = monthly_avg[monthly_avg['Product'] == prod].sort_values('Month_Num')
                    fig.add_trace(go.Scatterpolar(
                        r=prod_monthly['Quantity'].tolist() + [prod_monthly['Quantity'].iloc[0]],
                        theta=month_names + [month_names[0]],
                        name=prod,
                        line=dict(color=COLOR_PALETTE[i % len(COLOR_PALETTE)]),
                        fill='toself',
                        fillcolor=f"rgba({int(COLOR_PALETTE[i % len(COLOR_PALETTE)][1:3], 16)}, "
                                  f"{int(COLOR_PALETTE[i % len(COLOR_PALETTE)][3:5], 16)}, "
                                  f"{int(COLOR_PALETTE[i % len(COLOR_PALETTE)][5:7], 16)}, 0.1)"
                    ))
                fig.update_layout(
                    **load_chart_layout(),
                    title="Seasonal Consumption Pattern",
                    height=450,
                    polar=dict(
                        bgcolor=BG_COLOR,
                        radialaxis=dict(gridcolor=GRID_COLOR, showline=False),
                        angularaxis=dict(gridcolor=GRID_COLOR)
                    )
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("### 📊 Year-over-Year Growth Heatmap")
                yoy = filtered.groupby(['Year', 'Product'])['Quantity'].sum().reset_index()
                yoy_pivot = yoy.pivot(index='Product', columns='Year', values='Quantity')
                yoy_growth = yoy_pivot.pct_change(axis=1) * 100
                yoy_growth = yoy_growth.iloc[:, 1:]  # Drop first NaN column

                fig = go.Figure(data=go.Heatmap(
                    z=yoy_growth.values,
                    x=[str(y) for y in yoy_growth.columns],
                    y=yoy_growth.index,
                    colorscale=[[0, '#ef4444'], [0.5, '#1e293b'], [1, '#10b981']],
                    text=np.round(yoy_growth.values, 1),
                    texttemplate='%{text:.1f}%',
                    textfont=dict(size=10),
                    hovertemplate="Product: %{y}<br>Year: %{x}<br>Growth: %{z:.1f}%<extra></extra>",
                    colorbar=dict(title="Growth %")
                ))
                fig.update_layout(
                    **load_chart_layout(),
                    title="Year-over-Year Growth (%)",
                    height=450
                )
                st.plotly_chart(fig, use_container_width=True)

            # Box plot distribution
            st.markdown("### 📦 Consumption Distribution by Product")
            fig = go.Figure()
            for i, prod in enumerate(selected_products):
                prod_data = filtered[filtered['Product'] == prod]
                fig.add_trace(go.Box(
                    y=prod_data['Quantity'],
                    name=prod,
                    marker_color=COLOR_PALETTE[i % len(COLOR_PALETTE)],
                    boxmean='sd'
                ))
            fig.update_layout(
                **load_chart_layout(),
                title="Consumption Distribution",
                height=400,
                yaxis_title="Quantity (000 MT)",
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

    # ─── TAB 2: Pipeline EDA ─────────────────────────────────────────────────
    with tab2:
        pipe_df = load_pipeline_data()

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 🔗 Feature Correlation Heatmap")
            numeric_cols = ['Pipe_Size_mm', 'Thickness_mm', 'Max_Pressure_psi',
                            'Temperature_C', 'Corrosion_Impact_Percent', 'Thickness_Loss_mm',
                            'Material_Loss_Percent', 'Time_Years']
            corr = pipe_df[numeric_cols].corr()

            fig = go.Figure(data=go.Heatmap(
                z=corr.values,
                x=[c.replace('_', ' ') for c in corr.columns],
                y=[c.replace('_', ' ') for c in corr.index],
                colorscale=[[0, '#3b82f6'], [0.5, '#0a0e1a'], [1, '#ef4444']],
                text=np.round(corr.values, 2),
                texttemplate='%{text:.2f}',
                textfont=dict(size=9),
                zmin=-1, zmax=1
            ))
            fig.update_layout(
                **load_chart_layout(),
                title="Sensor Feature Correlations",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("### 🏭 Material vs Condition")
            mat_cond = pipe_df.groupby(['Material', 'Condition']).size().reset_index(name='Count')
            colors_map = {'Normal': '#10b981', 'Moderate': '#f59e0b', 'Critical': '#ef4444'}

            fig = go.Figure()
            for cond in ['Normal', 'Moderate', 'Critical']:
                data = mat_cond[mat_cond['Condition'] == cond]
                fig.add_trace(go.Bar(
                    x=data['Material'], y=data['Count'],
                    name=cond,
                    marker_color=colors_map[cond]
                ))
            fig.update_layout(
                **load_chart_layout(),
                title="Material Distribution by Condition",
                height=500,
                barmode='group',
                xaxis_title="Material",
                yaxis_title="Count"
            )
            st.plotly_chart(fig, use_container_width=True)

        # Sensor distributions by condition
        st.markdown("### 📏 Sensor Value Distributions by Condition")
        sensor_cols = ['Thickness_Loss_mm', 'Corrosion_Impact_Percent',
                       'Temperature_C', 'Max_Pressure_psi']
        fig = make_subplots(rows=2, cols=2, subplot_titles=[c.replace('_', ' ') for c in sensor_cols])

        for idx, col in enumerate(sensor_cols):
            row, colnum = idx // 2 + 1, idx % 2 + 1
            for cond, color in colors_map.items():
                data = pipe_df[pipe_df['Condition'] == cond][col]
                fig.add_trace(go.Violin(
                    y=data, name=cond, legendgroup=cond,
                    marker_color=color,
                    showlegend=(idx == 0),
                    box_visible=True, meanline_visible=True
                ), row=row, col=colnum)

        fig.update_layout(
            **load_chart_layout(),
            title="Sensor Distributions by Pipeline Condition",
            height=700,
            showlegend=True
        )
        st.plotly_chart(fig, use_container_width=True)

        # Scatter: Corrosion vs Thickness Loss
        st.markdown("### 🔍 Corrosion Impact vs Thickness Loss")
        fig = px.scatter(
            pipe_df, x='Corrosion_Impact_Percent', y='Thickness_Loss_mm',
            color='Condition',
            color_discrete_map=colors_map,
            size='Time_Years', size_max=15,
            hover_data=['Material', 'Grade', 'Pipe_Size_mm'],
            template=PLOTLY_TEMPLATE
        )
        fig.update_layout(
            **load_chart_layout(),
            title="Corrosion Impact vs Thickness Loss (bubble size = Time Years)",
            height=500,
            xaxis_title="Corrosion Impact (%)",
            yaxis_title="Thickness Loss (mm)"
        )
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: CONSUMPTION FORECASTING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Consumption Forecasting":
    render_top_banner(
        "Petroleum Consumption Forecasting",
        "Time-Series Machine Learning Predictions & Market Trends",
        slogan_primary="Serving the Nation with Trust",
        slogan_secondary="Powering India's Future Demand"
    )

    results = load_consumption_results()

    if results is None:
        st.warning("⚠️ Models not trained yet. Please run the training first.")
        st.markdown("Run this command in terminal:")
        st.code("python module_a_consumption.py", language="bash")

        if st.button("🚀 Train Models Now"):
            with st.spinner("Training all consumption models... This may take a few minutes."):
                from module_a_consumption import train_and_save_all
                results = train_and_save_all()
                st.cache_resource.clear()
                st.rerun()
    else:
        # Product selector
        products = [p for p in results.keys() if p != '_meta' and not p.startswith('_')]

        col1, col2 = st.columns([2, 1])
        with col1:
            selected_product = st.selectbox("🛢️ Select Product", products)
        with col2:
            forecast_months = st.slider("📅 Forecast Months Ahead", 6, 24, 12)

        if selected_product and selected_product in results:
            product_results = results[selected_product]
            meta = product_results['_meta']

            st.markdown("---")
            st.markdown(f"<h2 style='color:#000000 !important; font-weight:900; margin-bottom: 1rem;'>🛢️ Product Analysis & Forecast: <span style='color:#FF6600;'>{selected_product}</span></h2>", unsafe_allow_html=True)

            # Model Comparison Table
            st.markdown("### 📊 Model Performance Comparison")
            comparison_rows = []
            for model_name, result in product_results.items():
                if model_name == '_meta':
                    continue
                m = result['metrics']
                comparison_rows.append({
                    'Model': model_name,
                    'MAE': m['MAE'],
                    'RMSE': m['RMSE'],
                    'R²': m['R2'],
                    'MAPE (%)': m['MAPE'],
                    'Best': '🏆' if meta['best_model'] == model_name else ''
                })

            comp_df = pd.DataFrame(comparison_rows).sort_values('RMSE')
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # Metrics highlight
            best_name = meta['best_model']
            best_metrics = product_results[best_name]['metrics']

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("🏆 Best Model", best_name)
            c2.metric("📉 RMSE", f"{best_metrics['RMSE']:,.2f}")
            c3.metric("📊 R² Score", f"{best_metrics['R2']:.4f}")
            c4.metric("📈 MAPE", f"{best_metrics['MAPE']:.2f}%")

            st.markdown("---")

            # Actual vs Predicted chart
            st.markdown("### 📈 Actual vs Predicted — All Models")
            fig = go.Figure()

            # Plot actual values
            dates_test = meta['dates_test']
            y_test = meta['y_test']

            # Also plot training data
            dates_train = meta['dates_train']
            y_train = meta['y_train']

            fig.add_trace(go.Scatter(
                x=pd.to_datetime(dates_train), y=y_train,
                mode='lines', name='Training Data',
                line=dict(color='#475569', width=1.5, dash='dot'),
                opacity=0.6
            ))

            fig.add_trace(go.Scatter(
                x=pd.to_datetime(dates_test), y=y_test,
                mode='lines+markers', name='Actual (Test)',
                line=dict(color='#002B49', width=3),
                marker=dict(size=7, color='#002B49')
            ))

            # Plot predictions from ML models
            for i, (model_name, result) in enumerate(product_results.items()):
                if model_name == '_meta':
                    continue
                if model_name in ['ARIMA', 'Holt-Winters']:
                    if result.get('test_ts') is not None:
                        fig.add_trace(go.Scatter(
                            x=result['test_ts'].index, y=result['predictions'],
                            mode='lines', name=f"{model_name} Pred",
                            line=dict(color=COLOR_PALETTE[i % len(COLOR_PALETTE)], width=2.5, dash='dash'),
                            opacity=0.85
                        ))
                else:
                    fig.add_trace(go.Scatter(
                        x=pd.to_datetime(dates_test), y=result['predictions'],
                        mode='lines', name=f"{model_name} Pred",
                        line=dict(color=COLOR_PALETTE[i % len(COLOR_PALETTE)], width=2.5, dash='dash'),
                        opacity=0.85
                    ))

            fig.update_layout(
                **load_chart_layout(),
                title=f"{selected_product} — Actual vs All Model Predictions",
                height=550,
                xaxis_title="Date",
                yaxis_title="Quantity (000 MT)"
            )
            st.plotly_chart(fig, use_container_width=True)

            # Future Forecast
            st.markdown(f"### 🔮 Future Forecast — {forecast_months} Months Ahead")
            from module_a_consumption import forecast_future
            future_dates, future_preds = forecast_future(product_results, selected_product, forecast_months)

            if future_dates is not None:
                fig = go.Figure()

                # Historical data
                ml_df = meta['ml_df']
                fig.add_trace(go.Scatter(
                    x=ml_df['Date'], y=ml_df['Quantity'],
                    mode='lines', name='Historical',
                    line=dict(color='#FF6600', width=2.5),
                    fill='tozeroy', fillcolor='rgba(255,102,0,0.08)'
                ))

                # Forecast
                fig.add_trace(go.Scatter(
                    x=future_dates, y=future_preds,
                    mode='lines+markers', name=f'Forecast ({best_name})',
                    line=dict(color='#10b981', width=3, dash='dash'),
                    marker=dict(size=8, color='#10b981', symbol='diamond')
                ))

                # Confidence band (±10%)
                upper = future_preds * 1.1
                lower = future_preds * 0.9
                fig.add_trace(go.Scatter(
                    x=list(future_dates) + list(future_dates[::-1]),
                    y=list(upper) + list(lower[::-1]),
                    fill='toself', fillcolor='rgba(16,185,129,0.1)',
                    line=dict(color='rgba(0,0,0,0)'),
                    name='Confidence Band (±10%)'
                ))

                fig.update_layout(
                    **load_chart_layout(),
                    title=f"{selected_product} — {forecast_months}-Month Forecast using {best_name}",
                    height=500,
                    xaxis_title="Date",
                    yaxis_title="Quantity (000 MT)"
                )
                st.plotly_chart(fig, use_container_width=True)

                # Forecast table
                forecast_df = pd.DataFrame({
                    'Month': future_dates.strftime('%B %Y'),
                    'Predicted Quantity (000 MT)': [f"{v:,.2f}" for v in future_preds]
                })
                st.dataframe(forecast_df, use_container_width=True, hide_index=True)

            # Model performance radar chart
            st.markdown("### 🎯 Model Performance Radar")
            model_names_radar = []
            r2_vals = []
            rmse_vals = []
            mae_vals = []
            mape_vals = []

            for model_name, result in product_results.items():
                if model_name == '_meta':
                    continue
                m = result['metrics']
                if m['RMSE'] < 900:
                    model_names_radar.append(model_name)
                    r2_vals.append(max(0, m['R2']))
                    rmse_max = max(r['metrics']['RMSE'] for k, r in product_results.items()
                                   if k != '_meta' and r['metrics']['RMSE'] < 900)
                    rmse_vals.append(1 - m['RMSE'] / rmse_max if rmse_max > 0 else 0)
                    mae_max = max(r['metrics']['MAE'] for k, r in product_results.items()
                                  if k != '_meta' and r['metrics']['MAE'] < 900)
                    mae_vals.append(1 - m['MAE'] / mae_max if mae_max > 0 else 0)
                    mape_max = max(r['metrics']['MAPE'] for k, r in product_results.items()
                                   if k != '_meta' and r['metrics']['MAPE'] < 900)
                    mape_vals.append(1 - m['MAPE'] / mape_max if mape_max > 0 else 0)

            if model_names_radar:
                fig = go.Figure()
                categories = ['R² Score', 'RMSE (inv)', 'MAE (inv)', 'MAPE (inv)']

                for i, name in enumerate(model_names_radar):
                    fig.add_trace(go.Scatterpolar(
                        r=[r2_vals[i], rmse_vals[i], mae_vals[i], mape_vals[i]],
                        theta=categories,
                        fill='toself',
                        name=name,
                        line=dict(color=COLOR_PALETTE[i % len(COLOR_PALETTE)])
                    ))

                fig.update_layout(
                    **load_chart_layout(),
                    title="Model Performance Radar (higher = better)",
                    height=500,
                    polar=dict(
                        bgcolor=BG_COLOR,
                        radialaxis=dict(visible=True, range=[0, 1], gridcolor=GRID_COLOR),
                        angularaxis=dict(gridcolor=GRID_COLOR)
                    )
                )
                st.plotly_chart(fig, use_container_width=True)





# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4: PIPELINE PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Pipeline Prediction":
    render_top_banner(
        "Pipeline Predictive Maintenance & Failure Prevention",
        "Module B — 7 Classification ML Models & Real-time GIS Network Tracking",
        slogan_primary="Bringing Energy to Life",
        slogan_secondary="Safety & Reliability First"
    )

    results = load_pipeline_results()

    if results is None:
        st.warning("⚠️ Models not trained yet. Please run the training first.")
        st.code("python module_b_pipeline.py", language="bash")

        if st.button("🚀 Train Models Now"):
            with st.spinner("Training all pipeline models... This may take several minutes."):
                from module_b_pipeline import train_all_pipeline_models
                results = train_all_pipeline_models()
                st.cache_resource.clear()
                st.rerun()
    else:
        meta = results['_meta']
        class_names = meta['class_names']

        # Best model highlight
        best_name = meta['best_model']
        best_m = results[best_name]['metrics']

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Best Model Selected", best_name, "Optimal F1 Score", "🏆")
        with c2:
            render_kpi_card("Model Accuracy", f"{best_m['Accuracy']*100:.1f}%", "Stratified Test Set", "🎯")
        with c3:
            render_kpi_card("F1 Macro Score", f"{best_m['F1_Macro']:.4f}", "Balanced Precision/Recall", "📊")
        with c4:
            render_kpi_card("ROC-AUC Score", f"{best_m['ROC_AUC']:.4f}", "Class Separation Ability", "📈")

        st.markdown("---")

        tab_5km, tab_gis, tab1, tab2, tab3 = st.tabs([
            "📍 5km Sectional Risk Analyzer",
            "🗺️ GIS Pipeline Network Map",
            "📊 Model Comparison",
            "🔍 Detailed Analysis",
            "🔮 Live Prediction"
        ])

        # ─── TAB 5KM: Micro-Sectional 5km Risk Analyzer ────────────────────
        with tab_5km:
            render_5km_sectional_dashboard()

        # ─── TAB GIS: Interactive Map ───────────────────────────────────────
        with tab_gis:
            render_iocl_gis_map()

        # ─── TAB 1: Model Comparison ─────────────────────────────────────────
        with tab1:
            st.markdown("### 📊 All Models Performance")
            comp_rows = []
            for model_name, result in results.items():
                if model_name == '_meta':
                    continue
                m = result['metrics']
                comp_rows.append({
                    'Model': model_name,
                    'Accuracy': f"{m['Accuracy']*100:.1f}%",
                    'Precision': f"{m['Precision_Macro']:.4f}",
                    'Recall': f"{m['Recall_Macro']:.4f}",
                    'F1 Macro': f"{m['F1_Macro']:.4f}",
                    'ROC-AUC': f"{m['ROC_AUC']:.4f}",
                    'Best': '🏆' if best_name == model_name else ''
                })

            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

            # Bar chart comparison
            st.markdown("### 📊 Model Metrics Comparison")
            metrics_to_plot = ['Accuracy', 'Precision_Macro', 'Recall_Macro', 'F1_Macro', 'ROC_AUC']
            bar_data = []
            for model_name, result in results.items():
                if model_name == '_meta':
                    continue
                m = result['metrics']
                for metric in metrics_to_plot:
                    bar_data.append({
                        'Model': model_name,
                        'Metric': metric.replace('_', ' '),
                        'Value': m[metric]
                    })

            bar_df = pd.DataFrame(bar_data)
            fig = px.bar(
                bar_df, x='Model', y='Value', color='Metric',
                barmode='group',
                color_discrete_sequence=COLOR_PALETTE,
                template=PLOTLY_TEMPLATE
            )
            fig.update_layout(
                **load_chart_layout(),
                title="Model Performance Metrics (All 7 Models)",
                height=500,
                yaxis_title="Score",
                xaxis_title=""
            )
            st.plotly_chart(fig, use_container_width=True)

        # ─── TAB 2: Detailed Analysis ────────────────────────────────────────
        with tab2:
            model_select = st.selectbox(
                "Select Model for Detailed Analysis",
                [k for k in results.keys() if k != '_meta']
            )

            if model_select:
                result = results[model_select]
                m = result['metrics']

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(f"### 📊 Confusion Matrix — {model_select}")
                    cm = m['Confusion_Matrix']
                    fig = go.Figure(data=go.Heatmap(
                        z=cm,
                        x=class_names,
                        y=class_names,
                        colorscale=[[0, '#FFF0E6'], [0.5, '#FF8533'], [1, '#FF6600']],
                        text=cm,
                        texttemplate='<b>%{text}</b>',
                        textfont=dict(size=18, color='#000000'),
                        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
                    ))
                    fig.update_layout(
                        **load_chart_layout(),
                        title=f"Confusion Matrix — {model_select}",
                        height=400,
                        xaxis_title="Predicted",
                        yaxis_title="Actual"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.markdown(f"### 📋 Classification Report — {model_select}")
                    report = m['Classification_Report']
                    report_rows = []
                    for cls in class_names:
                        if cls in report:
                            report_rows.append({
                                'Class': cls,
                                'Precision': f"{report[cls]['precision']:.4f}",
                                'Recall': f"{report[cls]['recall']:.4f}",
                                'F1-Score': f"{report[cls]['f1-score']:.4f}",
                                'Support': int(report[cls]['support'])
                            })
                    st.dataframe(pd.DataFrame(report_rows), use_container_width=True, hide_index=True)

                    # Per-class metrics donut
                    if report_rows:
                        fig = go.Figure()
                        for i, row in enumerate(report_rows):
                            fig.add_trace(go.Bar(
                                x=['Precision', 'Recall', 'F1-Score'],
                                y=[float(row['Precision']), float(row['Recall']), float(row['F1-Score'])],
                                name=row['Class'],
                                marker_color=COLOR_PALETTE[i % len(COLOR_PALETTE)]
                            ))
                        fig.update_layout(
                            **load_chart_layout(),
                            title=f"Per-Class Metrics — {model_select}",
                            height=350,
                            barmode='group',
                            yaxis_title="Score"
                        )
                        st.plotly_chart(fig, use_container_width=True)

                # Feature Importance
                if 'Feature_Importance' in m:
                    st.markdown(f"### 🎯 Feature Importance — {model_select}")
                    feature_cols = meta['feature_cols']
                    importances = m['Feature_Importance']
                    feat_df = pd.DataFrame({
                        'Feature': [f.replace('_', ' ') for f in feature_cols],
                        'Importance': importances
                    }).sort_values('Importance', ascending=True).tail(15)

                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        y=feat_df['Feature'], x=feat_df['Importance'],
                        orientation='h',
                        marker=dict(
                            color=feat_df['Importance'],
                            colorscale=[[0, '#002B49'], [1, '#FF6600']]
                        ),
                        text=[f"{v:.4f}" for v in feat_df['Importance']],
                        textposition='outside',
                        textfont=dict(size=11, color='#000000')
                    ))
                    fig.update_layout(
                        **load_chart_layout(),
                        title=f"Top 15 Feature Importances — {model_select}",
                        height=500,
                        xaxis_title="Importance",
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # ─── TAB 3: Live Prediction ──────────────────────────────────────────
        with tab3:
            st.markdown("### 🔮 Live Pipeline Condition Prediction")
            st.markdown("Enter pipeline parameters to predict its condition:")
            st.markdown("")

            col1, col2, col3 = st.columns(3)

            with col1:
                pipe_size = st.number_input("Pipe Size (mm)", min_value=100, max_value=2000,
                                            value=800, step=50)
                thickness = st.number_input("Thickness (mm)", min_value=1.0, max_value=50.0,
                                            value=15.0, step=0.5)
                max_pressure = st.number_input("Max Pressure (psi)", min_value=100, max_value=5000,
                                               value=1500, step=100)

            with col2:
                temperature = st.number_input("Temperature (°C)", min_value=-50.0, max_value=200.0,
                                              value=50.0, step=1.0)
                corrosion = st.number_input("Corrosion Impact (%)", min_value=0.0, max_value=100.0,
                                            value=10.0, step=0.5)
                thickness_loss = st.number_input("Thickness Loss (mm)", min_value=0.0, max_value=30.0,
                                                 value=5.0, step=0.1)

            with col3:
                material_loss = st.number_input("Material Loss (%)", min_value=0.0, max_value=100.0,
                                                value=20.0, step=1.0)
                time_years = st.number_input("Time (Years)", min_value=0.1, max_value=50.0,
                                             value=10.0, step=0.5)

                pipe_df = load_pipeline_data()
                material = st.selectbox("Material", sorted(pipe_df['Material'].unique()))
                grade = st.selectbox("Grade", sorted(pipe_df['Grade'].unique()))

            st.markdown("")

            if st.button("🔍 Predict Condition", use_container_width=True):
                # Prepare features
                le_material = meta['le_material']
                le_grade = meta['le_grade']
                le_condition = meta['le_condition']
                scaler = meta['scaler']

                try:
                    mat_enc = le_material.transform([material])[0]
                except ValueError:
                    mat_enc = 0
                try:
                    grade_enc = le_grade.transform([grade])[0]
                except ValueError:
                    grade_enc = 0

                # Engineered features
                thickness_ratio = thickness_loss / thickness if thickness > 0 else 0
                remaining_thickness = thickness - thickness_loss
                pressure_per_mm = max_pressure / pipe_size if pipe_size > 0 else 0
                corrosion_rate = corrosion / time_years if time_years > 0 else 0
                material_loss_rate = material_loss / time_years if time_years > 0 else 0
                stress_factor = (max_pressure * pipe_size) / (2 * thickness) if thickness > 0 else 0
                temp_corr_interaction = temperature * corrosion

                features = np.array([[
                    pipe_size, thickness, max_pressure, temperature,
                    corrosion, thickness_loss, material_loss,
                    time_years, mat_enc, grade_enc,
                    thickness_ratio, remaining_thickness, pressure_per_mm,
                    corrosion_rate, material_loss_rate, stress_factor,
                    temp_corr_interaction
                ]])

                features_scaled = scaler.transform(features)

                # Predict with all models
                st.markdown("---")
                st.markdown("### 📊 Prediction Results")

                pred_cols = st.columns(4)
                colors_map = {'Normal': '🟢', 'Moderate': '🟡', 'Critical': '🔴'}

                predictions = {}
                for i, (model_name, result) in enumerate(results.items()):
                    if model_name == '_meta':
                        continue
                    model = result['model']
                    pred = model.predict(features_scaled)[0]
                    proba = model.predict_proba(features_scaled)[0]
                    pred_label = le_condition.inverse_transform([pred])[0]
                    predictions[model_name] = {
                        'label': pred_label,
                        'proba': proba,
                        'emoji': colors_map.get(pred_label, '⚪')
                    }

                    col_idx = i % 4
                    with pred_cols[col_idx]:
                        st.metric(
                            model_name,
                            f"{predictions[model_name]['emoji']} {pred_label}",
                            f"Confidence: {max(proba)*100:.1f}%"
                        )

                # Best model highlight
                st.markdown("---")
                best_pred = predictions[best_name]
                color_bg = {'Normal': '#10b981', 'Moderate': '#f59e0b', 'Critical': '#ef4444'}

                st.markdown(
                    f"""
                    <div style='
                        background: linear-gradient(135deg, {color_bg.get(best_pred["label"], "#3b82f6")}22, {color_bg.get(best_pred["label"], "#3b82f6")}11);
                        border: 2px solid {color_bg.get(best_pred["label"], "#3b82f6")};
                        border-radius: 16px;
                        padding: 2rem;
                        text-align: center;
                        margin: 1rem 0;
                    '>
                        <h2 style='color: {color_bg.get(best_pred["label"], "#3b82f6")}; margin:0;'>
                            {best_pred["emoji"]} Pipeline Condition: {best_pred["label"]}
                        </h2>
                        <p style='color: #94a3b8; margin-top: 0.5rem;'>
                            Predicted by {best_name} (Best Model) | Confidence: {max(best_pred["proba"])*100:.1f}%
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # Probability distribution
                st.markdown("### 📊 Probability Distribution (Best Model)")
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=class_names,
                    y=best_pred['proba'],
                    marker=dict(color=[color_bg.get(c, '#3b82f6') for c in class_names]),
                    text=[f"{p*100:.1f}%" for p in best_pred['proba']],
                    textposition='outside',
                    textfont=dict(size=14, color='#f0f4ff')
                ))
                fig.update_layout(
                    **load_chart_layout(),
                    title=f"Condition Probability — {best_name}",
                    height=350,
                    yaxis_title="Probability",
                    yaxis_range=[0, 1.15],
                    showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: 5KM SECTIONAL RISK ANALYZER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📍 5km Sectional Risk":
    render_top_banner(
        "5 km Micro-Sectional Pipeline Risk Analyzer",
        "High-Resolution Segment Failure Predictions & Telemetry Diagnostics",
        slogan_primary="Lifeline of the Nation",
        slogan_secondary="Zero Failure Infrastructure Target"
    )
    render_5km_sectional_dashboard()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5: MODEL COMPARISON & INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Comparison":
    render_top_banner(
        "Machine Learning Model Comparison & Benchmark Analytics",
        "Comprehensive Evaluation & Accuracy Metrics across 13 Predictive Models",
        slogan_primary="Excellence Through Innovation",
        slogan_secondary="Precision Analytics for Energy Security"
    )

    tab1, tab2 = st.tabs(["🛢️ Consumption Models", "⚙️ Pipeline Models"])

    # ─── TAB 1: Consumption Model Comparison ─────────────────────────────────
    with tab1:
        results = load_consumption_results()
        if results is None:
            st.warning("Train consumption models first: `python module_a_consumption.py`")
        else:
            # Overall summary
            summary_path = os.path.join(MODELS_DIR, 'consumption_model_summary.csv')
            if os.path.exists(summary_path):
                summary_df = pd.read_csv(summary_path)
                st.markdown("### 📊 Complete Model Summary")
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

                # Average performance by model
                st.markdown("### 📈 Average Performance by Model")
                avg_perf = summary_df.groupby('Model')[['MAE', 'RMSE', 'R2', 'MAPE']].mean().reset_index()
                avg_perf = avg_perf.sort_values('RMSE')

                fig = make_subplots(
                    rows=2, cols=2,
                    subplot_titles=['Mean RMSE', 'Mean R² Score', 'Mean MAE', 'Mean MAPE (%)']
                )

                for i, (metric, row, col) in enumerate([
                    ('RMSE', 1, 1), ('R2', 1, 2), ('MAE', 2, 1), ('MAPE', 2, 2)
                ]):
                    sorted_df = avg_perf.sort_values(metric, ascending=(metric != 'R2'))
                    fig.add_trace(go.Bar(
                        x=sorted_df['Model'],
                        y=sorted_df[metric],
                        marker_color=COLOR_PALETTE[i],
                        showlegend=False,
                        text=[f"{v:.2f}" for v in sorted_df[metric]],
                        textposition='outside',
                        textfont=dict(size=10)
                    ), row=row, col=col)

                fig.update_layout(
                    **load_chart_layout(),
                    height=600,
                    title="Average Metrics Across All Products"
                )
                st.plotly_chart(fig, use_container_width=True)

                # Best model per product
                st.markdown("### 🏆 Best Model per Product")
                best_per_product = summary_df[summary_df['Is_Best'] == '✓'][['Product', 'Model', 'RMSE', 'R2']]
                st.dataframe(best_per_product, use_container_width=True, hide_index=True)

                # Heatmap of R² by product and model
                st.markdown("### 🗺️ R² Score Heatmap: Model × Product")
                r2_pivot = summary_df.pivot(index='Model', columns='Product', values='R2')
                r2_pivot = r2_pivot.fillna(0)

                fig = go.Figure(data=go.Heatmap(
                    z=r2_pivot.values,
                    x=list(r2_pivot.columns),
                    y=list(r2_pivot.index),
                    colorscale=[[0, '#ef4444'], [0.5, '#1e293b'], [1, '#10b981']],
                    text=np.round(r2_pivot.values, 3),
                    texttemplate='%{text:.3f}',
                    textfont=dict(size=10),
                    zmin=-1, zmax=1,
                    colorbar=dict(title="R²")
                ))
                fig.update_layout(
                    **load_chart_layout(),
                    title="R² Score: Model × Product",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)

    # ─── TAB 2: Pipeline Model Comparison ────────────────────────────────────
    with tab2:
        results = load_pipeline_results()
        if results is None:
            st.warning("Train pipeline models first: `python module_b_pipeline.py`")
        else:
            summary_path = os.path.join(MODELS_DIR, 'pipeline_model_summary.csv')
            if os.path.exists(summary_path):
                summary_df = pd.read_csv(summary_path)
                st.markdown("### 📊 Classification Model Summary")
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

            # Radar chart comparing all models
            st.markdown("### 🎯 Model Performance Radar")
            model_names = []
            metrics_vals = {
                'Accuracy': [], 'Precision': [], 'Recall': [], 'F1': [], 'ROC-AUC': []
            }

            for model_name, result in results.items():
                if model_name == '_meta':
                    continue
                m = result['metrics']
                model_names.append(model_name)
                metrics_vals['Accuracy'].append(m['Accuracy'])
                metrics_vals['Precision'].append(m['Precision_Macro'])
                metrics_vals['Recall'].append(m['Recall_Macro'])
                metrics_vals['F1'].append(m['F1_Macro'])
                metrics_vals['ROC-AUC'].append(m['ROC_AUC'])

            fig = go.Figure()
            categories = list(metrics_vals.keys())

            for i, name in enumerate(model_names):
                vals = [metrics_vals[cat][i] for cat in categories]
                fig.add_trace(go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=categories + [categories[0]],
                    fill='toself',
                    name=name,
                    line=dict(color=COLOR_PALETTE[i % len(COLOR_PALETTE)]),
                    fillcolor=f"rgba({int(COLOR_PALETTE[i % len(COLOR_PALETTE)][1:3], 16)}, "
                              f"{int(COLOR_PALETTE[i % len(COLOR_PALETTE)][3:5], 16)}, "
                              f"{int(COLOR_PALETTE[i % len(COLOR_PALETTE)][5:7], 16)}, 0.1)"
                ))

            fig.update_layout(
                **load_chart_layout(),
                title="Model Performance Radar — All 7 Classifiers",
                height=550,
                polar=dict(
                    bgcolor=BG_COLOR,
                    radialaxis=dict(visible=True, range=[0, 1], gridcolor=GRID_COLOR),
                    angularaxis=dict(gridcolor=GRID_COLOR)
                )
            )
            st.plotly_chart(fig, use_container_width=True)

            # All confusion matrices
            st.markdown("### 📊 Confusion Matrices — All Models")
            models_list = [k for k in results.keys() if k != '_meta']
            n_models = len(models_list)
            n_cols = 4
            n_rows = (n_models + n_cols - 1) // n_cols

            fig = make_subplots(
                rows=n_rows, cols=n_cols,
                subplot_titles=models_list,
                horizontal_spacing=0.08,
                vertical_spacing=0.12
            )

            meta = results['_meta']
            class_names = meta['class_names']

            for idx, model_name in enumerate(models_list):
                cm = results[model_name]['metrics']['Confusion_Matrix']
                row = idx // n_cols + 1
                col = idx % n_cols + 1

                fig.add_trace(go.Heatmap(
                    z=cm, x=class_names, y=class_names,
                    colorscale=[[0, '#FFF0E6'], [0.5, '#FF8533'], [1, '#FF6600']],
                    text=cm, texttemplate='<b>%{text}</b>',
                    textfont=dict(size=14, color='#000000'),
                    showscale=False,
                    hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
                ), row=row, col=col)

            fig.update_layout(
                **load_chart_layout(),
                height=300 * n_rows,
                title="Confusion Matrices — All 7 Models"
            )
            st.plotly_chart(fig, use_container_width=True)

            # Key Insights
            st.markdown("### 💡 Key Insights & Recommendations")
            best_name = meta['best_model']
            best_m = results[best_name]['metrics']

            st.markdown(
                f"""
                <div style='
                    background: linear-gradient(135deg, rgba(59,130,246,0.1), rgba(139,92,246,0.05));
                    border: 1px solid rgba(59,130,246,0.3);
                    border-radius: 16px;
                    padding: 1.5rem 2rem;
                '>
                <h4 style='color:#3b82f6; margin-top:0;'>🏆 Best Performing Model: {best_name}</h4>
                <ul style='color:#94a3b8; line-height:2;'>
                    <li><b>Accuracy:</b> {best_m['Accuracy']*100:.1f}%</li>
                    <li><b>F1 Score (Macro):</b> {best_m['F1_Macro']:.4f}</li>
                    <li><b>ROC-AUC:</b> {best_m['ROC_AUC']:.4f}</li>
                    <li><b>Precision (Macro):</b> {best_m['Precision_Macro']:.4f}</li>
                    <li><b>Recall (Macro):</b> {best_m['Recall_Macro']:.4f}</li>
                </ul>
                <p style='color:#64748b; font-size:0.9rem; margin-bottom:0;'>
                    💡 The model was selected based on the highest F1 Macro score to account for class imbalance.
                    SMOTE oversampling was applied before training to ensure balanced representation of all pipeline conditions.
                </p>
                </div>
                """,
                unsafe_allow_html=True
            )
