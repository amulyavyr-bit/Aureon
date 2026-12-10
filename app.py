import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from analytics import (
    DEFAULT_STOCKS,
    BENCHMARK,
    fetch_data,
    calculate_returns,
    cumulative_returns,
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    maximum_drawdown,
    drawdown,
    moving_averages,
    correlation_matrix,
    performance_summary,
    simulate_portfolios,
    optimize_portfolio,
    efficient_frontier,
    portfolio_statistics,
    backtest_portfolio
)

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Aureon | Investment Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

ACCENT = "#B8ACDF"
BG = "#101014"
PANEL = "#19191F"
IVORY = "#E8E8EC"

COLORS = [
    "#B8ACDF", "#829B91", "#8495B7",
    "#C18D96", "#9383B8", "#C1A586",
    "#A0A0AE"
]

# VISUAL IDENTITY

st.markdown("""
<style>
.stApp {background:#101014;color:#E8E8EC;}
.block-container {max-width:1440px;padding:2.4rem 3rem 3rem;}
[data-testid="stSidebar"] {background:#15151B;border-right:1px solid #303039;}
[data-testid="stSidebar"] .block-container {padding-top:1.5rem;}
[data-testid="stMetric"] {background:#19191F;border:1px solid #303039;border-radius:8px;padding:14px 16px;min-width:0;}
[data-testid="stMetricValue"] {color:#E8E8EC;font-size:clamp(1.1rem,2vw,1.65rem);font-variant-numeric:tabular-nums;}
[data-testid="stMetricLabel"] p {font-size:.79rem;color:#A0A0AE;white-space:normal;}
h1,h2,h3 {color:#E8E8EC!important;font-weight:600!important;letter-spacing:-.025em;}
h1 {font-size:2rem!important;} h2 {font-size:1.5rem!important;} h3 {font-size:1.15rem!important;}
.stCaption, [data-testid="stCaptionContainer"] {color:#A0A0AE;}
.stButton button,.stDownloadButton button {border-radius:6px;border-color:#393944;}
[data-testid="stDataFrame"] {border:1px solid #303039;border-radius:7px;}
.aureon-brand {font-size:2.2rem;font-weight:650;letter-spacing:-.065em;color:#E8E8EC;line-height:1.1;}
.aureon-subtitle {font-size:.85rem;color:#A0A0AE;margin:8px 0 20px;}
.eyebrow {font-size:.68rem;letter-spacing:.16em;color:#B8ACDF;font-weight:600;margin-bottom:10px;}
[data-baseweb="tag"] {background:#343044!important;color:#E8E8EC!important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:6px;}
@media(max-width:700px){.block-container{padding:1.5rem 1rem;}}

.stApp, .stApp p, .stApp label, .stApp button, .stApp input {font-family: Arial, Helvetica, sans-serif;}
.stApp h1, .stApp h2 {font-family: Georgia, "Times New Roman", serif!important;font-weight:400!important;letter-spacing:-.025em;}
.stApp h3 {font-family:Arial,Helvetica,sans-serif!important;font-weight:500!important;letter-spacing:0;}
.aureon-brand {font-family:Georgia,"Times New Roman",serif;font-weight:400;letter-spacing:-.055em;font-size:2.5rem;}
.aureon-subtitle {font-size:.72rem;letter-spacing:.10em;text-transform:uppercase;margin:5px 0 22px;color:#AAA7B3;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:0;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.35rem;}
[data-testid="stSidebar"] [data-testid="stButton"] button {min-height:34px;padding:5px 12px;border:0;border-radius:3px;justify-content:flex-start;background:transparent;color:#C5C3CE;box-shadow:none;}
[data-testid="stSidebar"] [data-testid="stButton"] button p {font-size:.86rem;font-weight:400;}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {background:#292633;color:#D4C9F1;border-left:2px solid #B8ACDF;}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {background:#25232D;color:#E8E8EC;}
.nav-label,.settings-label {font-size:.67rem;text-transform:uppercase;letter-spacing:.14em;color:#A5A2B0;font-weight:500;}
.settings-label {border-top:1px solid #303039;padding-top:15px;margin:15px 0 7px;}
.sidebar-rule {border-top:1px solid #303039;margin:12px 0 6px;}
[data-testid="stSidebar"] [data-baseweb="tag"] {background:#343044!important;color:#E8E8EC!important;border-radius:3px;}
[data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p {font-size:1.35rem;}

</style>
""", unsafe_allow_html=True)


def style_chart(fig, height=430):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PANEL,
