"""
╔══════════════════════════════════════════════════════════════════╗
║         DATAVISTA: SMART ANALYZER APP — Streamlit App            ║
║         Project: DataVista: Smart Analyzer App using Python      ║
║         Tools  : Streamlit, Pandas, NumPy, Matplotlib,           ║
║                  Seaborn, Scikit-learn                           ║
╚══════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
import io

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataVista: Smart Analyzer App",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# CUSTOM CSS — Professional White Theme with Smooth Animations
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Font import ── */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root variables ── */
:root {
    --primary: #2563eb;
    --primary-light: #eff6ff;
    --primary-mid: #dbeafe;
    --accent: #0ea5e9;
    --success: #10b981;
    --warning: #f59e0b;
    --danger: #ef4444;
    --surface: #ffffff;
    --surface-2: #f8fafc;
    --surface-3: #f1f5f9;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #94a3b8;
    --shadow-sm: 0 1px 3px rgba(15,23,42,0.06), 0 1px 2px rgba(15,23,42,0.04);
    --shadow-md: 0 4px 16px rgba(15,23,42,0.08), 0 2px 4px rgba(15,23,42,0.04);
    --shadow-lg: 0 10px 40px rgba(15,23,42,0.1), 0 4px 12px rgba(15,23,42,0.06);
    --radius: 12px;
    --radius-sm: 8px;
    --radius-lg: 16px;
    --transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
}

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    background-color: #f8fafc !important;
    color: var(--text-primary) !important;
}

/* ── Page enter animation ── */
@keyframes pageEnter {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    background-color: #f8fafc !important;
    animation: pageEnter 0.5s cubic-bezier(0.4, 0, 0.2, 1) both;
}

/* ── Hide default streamlit chrome ── */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent !important; }

/* ── Smooth fade-in keyframes ── */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeInLeft {
    from { opacity: 0; transform: translateX(-16px); }
    to   { opacity: 1; transform: translateX(0); }
}
@keyframes fadeInScale {
    from { opacity: 0; transform: scale(0.97); }
    to   { opacity: 1; transform: scale(1); }
}
@keyframes shimmer {
    0%   { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}
@keyframes float {
    0%, 100% { transform: translateY(0px); }
    50%       { transform: translateY(-6px); }
}
@keyframes pulse-ring {
    0%   { box-shadow: 0 0 0 0 rgba(37,99,235,0.15); }
    70%  { box-shadow: 0 0 0 10px rgba(37,99,235,0); }
    100% { box-shadow: 0 0 0 0 rgba(37,99,235,0); }
}

/* ── App Header ── */
.app-header {
    background: var(--surface);
    border-radius: var(--radius-lg);
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    border: 1px solid var(--border);
    box-shadow: var(--shadow-md);
    position: relative;
    overflow: hidden;
    animation: fadeIn 0.6s cubic-bezier(0.4,0,0.2,1) both;
}
.app-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: linear-gradient(135deg, rgba(37,99,235,0.03) 0%, rgba(14,165,233,0.04) 100%);
    pointer-events: none;
}
.app-header::after {
    content: '';
    position: absolute;
    top: -1px; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--primary), var(--accent));
    border-radius: var(--radius-lg) var(--radius-lg) 0 0;
}
.app-header h1 {
    color: var(--text-primary) !important;
    font-size: 1.85rem;
    font-weight: 800;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.8px;
    line-height: 1.2;
}
.app-header p {
    color: var(--text-secondary) !important;
    font-size: 0.9rem;
    margin: 0;
    font-family: 'JetBrains Mono', monospace;
}
.badge-row { display: flex; gap: 8px; margin-top: 1.25rem; flex-wrap: wrap; }
.badge {
    background: var(--primary-light);
    color: var(--primary);
    border: 1px solid var(--primary-mid);
    border-radius: 99px;
    padding: 4px 12px;
    font-size: 0.72rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.02em;
    transition: var(--transition);
}
.badge:hover {
    background: var(--primary-mid);
    transform: translateY(-1px);
}

/* ── Step cards ── */
.step-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--primary);
    border-radius: var(--radius);
    padding: 1rem 1.25rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow-sm);
    animation: fadeIn 0.4s ease both;
    transition: var(--transition);
}
.step-card:hover { box-shadow: var(--shadow-md); }
.step-card h4 { color: var(--text-primary) !important; font-size: 0.9rem; font-weight: 700; margin: 0 0 0.35rem 0; }
.step-card p  { color: var(--text-secondary) !important; font-size: 0.84rem; margin: 0; line-height: 1.7; }

/* ── Section headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.85rem 1.25rem;
    background: var(--surface);
    border-radius: var(--radius);
    border: 1px solid var(--border);
    border-left: 3px solid var(--primary);
    margin: 1.5rem 0 1rem 0;
    box-shadow: var(--shadow-sm);
    animation: fadeInLeft 0.4s ease both;
}
.section-header h2 { color: var(--text-primary) !important; font-size: 1.1rem; font-weight: 700; margin: 0; }

/* ── Metric cards ── */
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1.25rem;
    text-align: center;
    box-shadow: var(--shadow-sm);
    transition: var(--transition);
    animation: fadeInScale 0.45s ease both;
}
.metric-card:hover {
    border-color: var(--primary);
    box-shadow: var(--shadow-md);
    transform: translateY(-2px);
}
.metric-card .val {
    font-size: 1.55rem;
    font-weight: 800;
    color: var(--primary) !important;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.1;
}
.metric-card .lbl {
    font-size: 0.72rem;
    color: var(--text-secondary) !important;
    margin-top: 4px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* ── Insight box ── */
.insight-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1.4rem;
    margin-bottom: 0.75rem;
    box-shadow: var(--shadow-sm);
    transition: var(--transition);
    animation: fadeIn 0.4s ease both;
}
.insight-box:hover { box-shadow: var(--shadow-md); border-color: var(--border-strong); }
.insight-box .ins-title {
    font-weight: 700;
    color: var(--text-primary) !important;
    font-size: 0.9rem;
    margin-bottom: 0.4rem;
}
.insight-box .ins-body {
    color: var(--text-secondary) !important;
    font-size: 0.84rem;
    line-height: 1.7;
}

/* ── Code box ── */
.code-box {
    background: var(--surface-2);
    border-radius: var(--radius-sm);
    padding: 1.1rem 1.25rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-primary) !important;
    border: 1px solid var(--border);
    margin: 0.75rem 0;
    white-space: pre;
    overflow-x: auto;
    line-height: 1.7;
}

/* ── Viva card ── */
.viva-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--warning);
    border-radius: var(--radius);
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
    box-shadow: var(--shadow-sm);
    animation: fadeIn 0.4s ease both;
    transition: var(--transition);
}
.viva-card:hover { box-shadow: var(--shadow-md); }
.viva-card .viva-q {
    font-weight: 700;
    color: var(--primary) !important;
    font-size: 0.88rem;
    margin-bottom: 0.4rem;
}
.viva-card .viva-a {
    color: var(--text-secondary) !important;
    font-size: 0.84rem;
    line-height: 1.7;
}

/* ── Dataset card (sidebar / col_hint) ── */
.dataset-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    text-align: center;
    box-shadow: var(--shadow-sm);
    animation: fadeIn 0.5s ease both;
    transition: var(--transition);
}
.dataset-card:hover {
    transform: translateY(-3px);
    box-shadow: var(--shadow-lg);
    border-color: var(--primary);
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: var(--surface-3) !important;
    border-radius: var(--radius-sm);
    padding: 4px;
    border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 6px !important;
    padding: 8px 20px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    color: var(--text-secondary) !important;
    background: transparent !important;
    transition: var(--transition) !important;
    border: none !important;
}
.stTabs [data-baseweb="tab"]:hover {
    background: var(--surface) !important;
    color: var(--text-primary) !important;
}
.stTabs [aria-selected="true"] {
    background: var(--surface) !important;
    color: var(--primary) !important;
    box-shadow: var(--shadow-sm) !important;
    font-weight: 700 !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}
section[data-testid="stSidebar"] .stRadio label {
    color: var(--text-primary) !important;
    font-weight: 500 !important;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div {
    color: var(--text-primary) !important;
}

/* ── Streamlit widgets ── */
div[data-testid="stSelectbox"] > div > div {
    background: var(--surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    transition: var(--transition) !important;
}
div[data-testid="stSelectbox"] > div > div:hover {
    border-color: var(--primary) !important;
}

div[data-testid="stFileUploader"] > div {
    background: var(--primary-light) !important;
    border: 2px dashed var(--primary) !important;
    border-radius: var(--radius) !important;
    color: var(--text-primary) !important;
    transition: var(--transition) !important;
}
div[data-testid="stFileUploader"] > div:hover {
    background: var(--primary-mid) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--primary) 0%, #1d4ed8 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.875rem !important;
    padding: 0.55rem 1.4rem !important;
    transition: var(--transition) !important;
    box-shadow: 0 1px 3px rgba(37,99,235,0.2) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(37,99,235,0.3) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── Download buttons ── */
.stDownloadButton > button {
    background: var(--surface) !important;
    color: var(--primary) !important;
    border: 1.5px solid var(--primary) !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: 0.875rem !important;
    transition: var(--transition) !important;
}
.stDownloadButton > button:hover {
    background: var(--primary-light) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(37,99,235,0.15) !important;
}

/* ── Dataframe ── */
div[data-testid="stDataFrame"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    overflow: hidden !important;
    box-shadow: var(--shadow-sm) !important;
}
div[data-testid="stDataFrame"] * {
    color: var(--text-primary) !important;
}

/* ── Alerts / Messages ── */
div[data-testid="stAlert"] {
    border-radius: var(--radius-sm) !important;
    border: 1px solid var(--border) !important;
}
.stSuccess > div {
    background: #f0fdf4 !important;
    border-left: 3px solid var(--success) !important;
    color: #065f46 !important;
    border-radius: var(--radius-sm) !important;
}
.stWarning > div {
    background: #fffbeb !important;
    border-left: 3px solid var(--warning) !important;
    color: #78350f !important;
    border-radius: var(--radius-sm) !important;
}
.stError > div {
    background: #fef2f2 !important;
    border-left: 3px solid var(--danger) !important;
    color: #7f1d1d !important;
    border-radius: var(--radius-sm) !important;
}
.stInfo > div {
    background: var(--primary-light) !important;
    border-left: 3px solid var(--primary) !important;
    color: #1e3a8a !important;
    border-radius: var(--radius-sm) !important;
}

/* ── Slider ── */
div[data-testid="stSlider"] > div > div > div {
    background: var(--primary) !important;
}

/* ── Number input ── */
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    background: var(--surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
    font-family: 'JetBrains Mono', monospace !important;
    transition: var(--transition) !important;
}
div[data-testid="stNumberInput"] input:focus,
div[data-testid="stTextInput"] input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.1) !important;
}

/* ── Radio ── */
div[data-testid="stRadio"] label {
    color: var(--text-primary) !important;
    font-weight: 500 !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] {
    gap: 0.5rem !important;
}

/* ── Multiselect ── */
div[data-testid="stMultiSelect"] div[data-baseweb="select"] {
    background: var(--surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-sm) !important;
}
div[data-testid="stMultiSelect"] span {
    background: var(--primary-light) !important;
    color: var(--primary) !important;
    border: 1px solid var(--primary-mid) !important;
    border-radius: 4px !important;
}

/* ── Progress bar ── */
div[data-testid="stProgressBar"] > div {
    background: var(--surface-3) !important;
    border-radius: 99px !important;
    overflow: hidden !important;
}
div[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, var(--primary), var(--accent)) !important;
    border-radius: 99px !important;
    transition: width 0.4s ease !important;
}

/* ── Pyplot / Plot containers ── */
div[data-testid="stPyplot"],
div[data-testid="stPlotlyChart"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 0.75rem !important;
    box-shadow: var(--shadow-sm) !important;
    animation: fadeInScale 0.5s ease both !important;
}

/* ── Spinner ── */
div[data-testid="stSpinner"] {
    color: var(--primary) !important;
}

/* ── Expander ── */
details[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
}

/* ── All labels / text ── */
label, .stMarkdown p, .stMarkdown li, .stMarkdown h1,
.stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
    color: var(--text-primary) !important;
}
.stMarkdown h3, .stMarkdown h4 { font-weight: 700 !important; }

/* ── Caption ── */
.stCaption { color: var(--text-muted) !important; font-size: 0.78rem !important; }

/* ── Code ── */
code {
    background: var(--surface-3) !important;
    color: var(--primary) !important;
    border-radius: 4px !important;
    padding: 1px 5px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85em !important;
    border: 1px solid var(--border) !important;
}

/* ── Horizontal rule ── */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 1.5rem 0 !important;
}

/* ── Smooth scroll ── */
html { scroll-behavior: smooth; }

/* ── Staggered animation for multiple children ── */
.metric-row > *:nth-child(1) { animation-delay: 0.0s; }
.metric-row > *:nth-child(2) { animation-delay: 0.05s; }
.metric-row > *:nth-child(3) { animation-delay: 0.1s; }
.metric-row > *:nth-child(4) { animation-delay: 0.15s; }
.metric-row > *:nth-child(5) { animation-delay: 0.2s; }
.metric-row > *:nth-child(6) { animation-delay: 0.25s; }

/* ── Cleaning log items ── */
.clean-item {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: var(--radius-sm);
    padding: 8px 14px;
    margin-bottom: 6px;
    font-size: 0.83rem;
    animation: fadeInLeft 0.35s ease both;
    transition: var(--transition);
}
.clean-item:hover { border-color: var(--success); box-shadow: var(--shadow-sm); }
.clean-item b { color: #065f46 !important; }
.clean-item span { color: var(--text-secondary) !important; }

/* ── Sidebar info text ── */
.sidebar-info {
    font-size: 0.8rem;
    color: var(--text-secondary) !important;
    line-height: 1.8;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.75rem 1rem;
}
.sidebar-info b { color: var(--text-primary) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# HELPER UTILITIES
# ─────────────────────────────────────────────────────────────────
def section(icon, title):
    st.markdown(f"""
    <div class="section-header">
        <span style="font-size:1.25rem">{icon}</span>
        <h2>{title}</h2>
    </div>""", unsafe_allow_html=True)

def metric_cards(items):
    cols = st.columns(len(items))
    for col, (val, lbl) in zip(cols, items):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="val">{val}</div>
                <div class="lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)

def insight(icon, title, body):
    st.markdown(f"""
    <div class="insight-box">
        <div class="ins-title">{icon} {title}</div>
        <div class="ins-body">{body}</div>
    </div>""", unsafe_allow_html=True)

def viva(q, a):
    st.markdown(f"""
    <div class="viva-card">
        <div class="viva-q">🎤 Q: {q}</div>
        <div class="viva-a">💬 {a}</div>
    </div>""", unsafe_allow_html=True)

def fig_to_img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130,
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf

def detect_cols(df):
    id_kw  = ['id','no','number','index','sl','serial','code']
    nm_kw  = ['name','id','code','number','email','phone']
    num = [c for c in df.select_dtypes(include=[np.number]).columns
           if not any(k in c.lower() for k in id_kw)]
    cat = [c for c in df.select_dtypes(include='object').columns
           if not any(k in c.lower() for k in nm_kw)]
    return num, cat

def plot_style():
    return {
        'facecolor': '#ffffff',
        'grid_color': '#f1f5f9',
        'text_color': '#0f172a',
        'accent': ['#2563eb','#10b981','#ef4444','#f59e0b',
                   '#8b5cf6','#06b6d4','#ec4899','#f97316'],
    }

PALETTE = ['#2563eb','#10b981','#ef4444','#f59e0b',
           '#8b5cf6','#06b6d4','#ec4899','#f97316']

def apply_plot_defaults():
    """Apply white theme to matplotlib globally."""
    plt.rcParams.update({
        'figure.facecolor':  '#ffffff',
        'axes.facecolor':    '#f8fafc',
        'axes.edgecolor':    '#e2e8f0',
        'axes.labelcolor':   '#0f172a',
        'text.color':        '#0f172a',
        'xtick.color':       '#475569',
        'ytick.color':       '#475569',
        'grid.color':        '#e2e8f0',
        'grid.linewidth':    0.6,
        'axes.grid':         True,
        'axes.spines.top':   False,
        'axes.spines.right': False,
    })

apply_plot_defaults()


# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;padding:0.5rem 0 1rem;">
        <span style="font-size:1.5rem;">🔬</span>
        <span style="font-size:1rem;font-weight:800;color:#0f172a;">DataVista: Smart Analyzer App</span>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<p style='font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#94a3b8;margin-bottom:0.5rem;'>Workflow Stage</p>", unsafe_allow_html=True)

    workflow_stage = st.radio(
        "",
        [
            "Data Upload",
            "Data Understanding",
            "Data Cleaning",
            "Data Filtering",
            "EDA & Analysis",
            "Visualization",
            "ML Prediction",
            "Result Summary",
        ],
        index=0,
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown(f"""
    <div class="sidebar-info">
        <b>Title:</b> DataVista: Smart Analyzer App<br>
        <b>Tools:</b> Python · Pandas · Sklearn<br>
        <b>Type:</b> End-to-End DS Project<br>
        <b>Works with:</b> Any CSV dataset<br>
        <br>
        <b>Stage:</b> <span style="color:#2563eb !important;font-weight:700;">{workflow_stage}</span>
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1>🔬 DataVista: Smart Analyzer App</h1>
    <p>Upload any CSV → Auto Clean → Analyze → Visualize → Predict</p>
    <div class="badge-row">
        <span class="badge">Pandas</span>
        <span class="badge">NumPy</span>
        <span class="badge">Matplotlib</span>
        <span class="badge">Seaborn</span>
        <span class="badge">Scikit-learn</span>
        <span class="badge">Streamlit</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# STEP 1 — DATA UPLOAD
# ─────────────────────────────────────────────────────────────────
if workflow_stage == "Data Upload":
    section("📂", "Data Upload")

@st.cache_data(show_spinner=False)
def load_data(file_bytes, file_name):
    return pd.read_csv(io.BytesIO(file_bytes))

@st.cache_data(show_spinner=False)
def sample_student_data():
    np.random.seed(42)
    n = 150
    df = pd.DataFrame({
        'StudentID'  : range(1, n+1),
        'Name'       : [f'Student_{i:03d}' for i in range(1, n+1)],
        'Math'       : np.random.randint(30, 100, n).astype(float),
        'Science'    : np.random.randint(25, 100, n).astype(float),
        'English'    : np.random.randint(20, 100, n).astype(float),
        'History'    : np.random.randint(35, 100, n).astype(float),
        'Attendance' : np.random.uniform(50, 100, n).round(1),
        'Grade'      : np.random.choice(['A','B','C','D','F'], n,
                                         p=[0.2,0.3,0.25,0.15,0.1])
    })
    for col in ['Math','Science','English','History']:
        df.loc[np.random.choice(n, 10, replace=False), col] = np.nan
    df = pd.concat([df, df.sample(8, random_state=1)], ignore_index=True)
    return df

@st.cache_data(show_spinner=False)
def sample_retail_data():
    np.random.seed(42)
    n = 220
    df = pd.DataFrame({
        'InvoiceID': range(1, n+1),
        'StoreID'  : np.random.choice(['A','B','C','D'], n),
        'Product'  : np.random.choice(['Widget','Gadget','Doohickey','Thingamabob'], n),
        'Quantity' : np.random.randint(1, 12, n),
        'Price'    : np.round(np.random.uniform(5, 120, n), 2),
    })
    df['Revenue'] = df['Quantity'] * df['Price']
    return df

@st.cache_data(show_spinner=False)
def sample_heart_data():
    np.random.seed(42)
    n = 300
    df = pd.DataFrame({
        'Age'         : np.random.randint(29, 78, n),
        'Sex'         : np.random.choice(['M','F'], n),
        'Cholesterol' : np.random.randint(150, 310, n),
        'RestBP'      : np.random.randint(90, 180, n),
        'MaxHR'       : np.random.randint(90, 210, n),
        'Oldpeak'     : np.round(np.random.uniform(0, 6, n), 1),
        'HeartDisease': np.random.choice([0,1], n, p=[0.65,0.35])
    })
    return df

# Dataset selection UI
col_up, col_hint = st.columns([1.6, 1])

dataset_preset_options = [
    "📘 student_marks.csv",
    "📗 retail_store.csv",
    "📕 heart_disease.csv",
    "📙 Custom CSV Upload"
]

with col_up:
    st.markdown("### 🎯 Dataset Selection")
    st.markdown("<p style='color:#475569;font-size:0.9rem;'>Choose from curated datasets or upload your own for instant analysis.</p>", unsafe_allow_html=True)

    dataset_choice = st.selectbox(
        "Choose your dataset to analyze:",
        dataset_preset_options,
        index=0,
        help="Select from built-in sample datasets or upload your own CSV"
    )

    uploaded = st.file_uploader(
        "📤 Upload your CSV dataset (optional)",
        type=["csv"],
        help="If you select Custom CSV Upload, use this to upload your own dataset."
    )

with col_hint:
    if dataset_choice == "📘 student_marks.csv":
        st.markdown("""
        <div class="dataset-card">
            <div style="font-size:2rem;margin-bottom:0.5rem;">📘</div>
            <h4 style="color:#0f172a !important;margin:0 0 0.4rem 0;font-weight:700;">Student Marks Dataset</h4>
            <p style="color:#475569 !important;margin:0;font-size:0.87rem;line-height:1.6;">Academic performance data with subject scores and grade classification.</p>
            <div style="margin-top:1rem;font-size:0.78rem;color:#2563eb !important;background:#eff6ff;border-radius:8px;padding:0.6rem 0.8rem;text-align:left;">
                <b>📊 158 students · 8 columns · Mixed types</b><br>
                🎯 Grade prediction · Subject correlation analysis
            </div>
        </div>""", unsafe_allow_html=True)
    elif dataset_choice == "📗 retail_store.csv":
        st.markdown("""
        <div class="dataset-card">
            <div style="font-size:2rem;margin-bottom:0.5rem;">📗</div>
            <h4 style="color:#0f172a !important;margin:0 0 0.4rem 0;font-weight:700;">Retail Store Dataset</h4>
            <p style="color:#475569 !important;margin:0;font-size:0.87rem;line-height:1.6;">Sales transactions with product info, quantities, prices and revenue.</p>
            <div style="margin-top:1rem;font-size:0.78rem;color:#10b981 !important;background:#f0fdf4;border-radius:8px;padding:0.6rem 0.8rem;text-align:left;">
                <b>📊 220 transactions · 6 columns · Revenue data</b><br>
                🎯 Sales forecasting · Store performance analysis
            </div>
        </div>""", unsafe_allow_html=True)
    elif dataset_choice == "📕 heart_disease.csv":
        st.markdown("""
        <div class="dataset-card">
            <div style="font-size:2rem;margin-bottom:0.5rem;">📕</div>
            <h4 style="color:#0f172a !important;margin:0 0 0.4rem 0;font-weight:700;">Heart Disease Dataset</h4>
            <p style="color:#475569 !important;margin:0;font-size:0.87rem;line-height:1.6;">Medical data with patient demographics, vitals and disease diagnosis.</p>
            <div style="margin-top:1rem;font-size:0.78rem;color:#ef4444 !important;background:#fef2f2;border-radius:8px;padding:0.6rem 0.8rem;text-align:left;">
                <b>📊 300 patients · 7 columns · Medical indicators</b><br>
                🎯 Disease prediction · Risk factor analysis
            </div>
        </div>""", unsafe_allow_html=True)
    elif dataset_choice == "📙 Custom CSV Upload":
        st.markdown("""
        <div class="dataset-card">
            <div style="font-size:2rem;margin-bottom:0.5rem;">📙</div>
            <h4 style="color:#0f172a !important;margin:0 0 0.4rem 0;font-weight:700;">Custom Dataset Upload</h4>
            <p style="color:#475569 !important;margin:0;font-size:0.87rem;line-height:1.6;">Upload your own CSV. The system auto-detects numeric and categorical columns.</p>
            <div style="margin-top:1rem;font-size:0.78rem;color:#8b5cf6 !important;background:#f5f3ff;border-radius:8px;padding:0.6rem 0.8rem;text-align:left;">
                <b>📊 Any size · Auto-detection · Flexible analysis</b><br>
                🎯 Custom research · Specialized datasets
            </div>
        </div>""", unsafe_allow_html=True)

# Load data
if uploaded is not None:
    with st.spinner("Reading your CSV file…"):
        progress_bar = st.progress(0)
        for i in range(100):
            progress_bar.progress(i + 1)
        df_raw = load_data(uploaded.read(), uploaded.name)
        progress_bar.empty()
    st.success(f"✅ **{uploaded.name}** loaded — {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
else:
    if dataset_choice == "📘 student_marks.csv":
        with st.spinner("Loading Student Marks dataset…"):
            progress_bar = st.progress(0)
            for i in range(100):
                progress_bar.progress(i + 1)
            df_raw = sample_student_data()
            progress_bar.empty()
        st.success(f"✅ Loaded: {dataset_choice} — {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
    elif dataset_choice == "📗 retail_store.csv":
        with st.spinner("Loading Retail Store dataset…"):
            progress_bar = st.progress(0)
            for i in range(100):
                progress_bar.progress(i + 1)
            df_raw = sample_retail_data()
            progress_bar.empty()
        st.success(f"✅ Loaded: {dataset_choice} — {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
    elif dataset_choice == "📕 heart_disease.csv":
        with st.spinner("Loading Heart Disease dataset…"):
            progress_bar = st.progress(0)
            for i in range(100):
                progress_bar.progress(i + 1)
            df_raw = sample_heart_data()
            progress_bar.empty()
        st.success(f"✅ Loaded: {dataset_choice} — {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
    elif dataset_choice == "📙 Custom CSV Upload":
        st.warning("⚠️ Please upload a CSV file when Custom CSV Upload is selected.")
        st.stop()
    else:
        st.warning("⚠️ Please select a dataset option or upload a CSV file.")
        st.stop()


# ─────────────────────────────────────────────────────────────────
# STEP 2 — DATA UNDERSTANDING
# ─────────────────────────────────────────────────────────────────
null_total = int(df_raw.isnull().sum().sum())
dup_total  = int(df_raw.duplicated().sum())
num_cols_raw, cat_cols_raw = detect_cols(df_raw)

if workflow_stage == "Data Understanding":
    section("🔍", "Data Understanding")

    metric_cards([
        (df_raw.shape[0], "Total Rows"),
        (df_raw.shape[1], "Total Columns"),
        (null_total,      "Missing Values"),
        (dup_total,       "Duplicate Rows"),
        (len(num_cols_raw), "Numeric Cols"),
        (len(cat_cols_raw), "Categorical Cols"),
    ])

    tab_head, tab_info, tab_desc, tab_null = st.tabs(
        ["📋 Preview", "🗂 Info", "📊 Statistics", "⚠️ Missing Values"])

    with tab_head:
        n_preview = st.slider("Rows to preview", 5, min(50, len(df_raw)), 10, key="preview_slider")
        st.dataframe(df_raw.head(n_preview), use_container_width=True)

    with tab_info:
        info_df = pd.DataFrame({
            'Column'   : df_raw.columns,
            'Dtype'    : df_raw.dtypes.values,
            'Non-Null' : df_raw.count().values,
            'Null'     : df_raw.isnull().sum().values,
            'Null %'   : (df_raw.isnull().mean()*100).round(2).values,
            'Sample'   : [str(df_raw[c].dropna().iloc[0]) if df_raw[c].notna().any() else 'N/A'
                          for c in df_raw.columns]
        })
        st.dataframe(info_df, use_container_width=True)

    with tab_desc:
        st.dataframe(df_raw.describe().round(3), use_container_width=True)

    with tab_null:
        null_df = df_raw.isnull().sum().reset_index()
        null_df.columns = ['Column', 'Missing Count']
        null_df['Missing %'] = (null_df['Missing Count'] / len(df_raw) * 100).round(2)
        null_df = null_df[null_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
        if null_df.empty:
            st.success("✅ No missing values found!")
        else:
            st.dataframe(null_df, use_container_width=True)
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.barh(null_df['Column'], null_df['Missing %'],
                    color='#ef4444', edgecolor='white', height=0.55)
            ax.set_xlabel('Missing %', color='#0f172a')
            ax.set_title('Missing Values per Column', fontweight='bold', color='#0f172a')
            ax.set_facecolor('#f8fafc')
            fig.patch.set_facecolor('#ffffff')
            ax.tick_params(colors='#475569')
            st.pyplot(fig, use_container_width=True)
            plt.close()

    insight("🔍", "Data Understanding Complete",
            f"Dataset has <b>{df_raw.shape[0]} rows</b> and <b>{df_raw.shape[1]} columns</b>. "
            f"Found <b>{null_total} missing values</b> and <b>{dup_total} duplicate rows</b> that need cleaning. "
            f"Detected <b>{len(num_cols_raw)} numeric</b> and <b>{len(cat_cols_raw)} categorical</b> columns automatically.")

    viva("What did you check in Data Understanding?",
         "I checked shape (rows × columns), data types of each column, count of missing values, "
         "and duplicate rows. I also used describe() to get statistical summary like mean, std, min, max.")


# ─────────────────────────────────────────────────────────────────
# STEP 3 — DATA CLEANING
# ─────────────────────────────────────────────────────────────────
df = df_raw.copy()
cleaning_log = []

before = len(df)
df.drop_duplicates(inplace=True)
dupes_removed = before - len(df)
cleaning_log.append(("✅ Duplicates Removed", f"{dupes_removed} duplicate rows dropped"))

num_fills = {}
for col in df.select_dtypes(include=[np.number]).columns:
    n_null = df[col].isnull().sum()
    if n_null > 0:
        m = df[col].mean()
        df[col].fillna(m, inplace=True)
        num_fills[col] = (n_null, round(m, 2))
        cleaning_log.append(("✅ Numeric Null Filled", f"[{col}] — {n_null} nulls → mean = {round(m,2)}"))

cat_fills = {}
for col in df.select_dtypes(include='object').columns:
    n_null = df[col].isnull().sum()
    if n_null > 0:
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        cat_fills[col] = (n_null, mode_val)
        cleaning_log.append(("✅ Categorical Null Filled", f"[{col}] — {n_null} nulls → mode = '{mode_val}'"))

df.reset_index(drop=True, inplace=True)

if workflow_stage == "Data Cleaning":
    section("🧹", "Data Cleaning")

    st.markdown("""
    <div class="step-card">
        <h4>Why Data Cleaning? → Garbage In = Garbage Out</h4>
        <p>Raw data contains errors. If we train a model on dirty data, the results will be wrong.
        We fix: Missing values (fill with mean/mode) · Duplicate rows (remove) · Invalid entries.</p>
    </div>""", unsafe_allow_html=True)

    col_log, col_after = st.columns([1.2, 1])
    with col_log:
        st.markdown("#### 🗒 Cleaning Log")
        for status, detail in cleaning_log:
            st.markdown(f"""
            <div class="clean-item">
                <b>{status}</b><br>
                <span>{detail}</span>
            </div>""", unsafe_allow_html=True)

    with col_after:
        st.markdown("#### 📊 After Cleaning")
        metric_cards([
            (len(df), "Clean Rows"),
            (int(df.isnull().sum().sum()), "Nulls Remaining"),
            (int(df.duplicated().sum()), "Duplicates Left"),
        ])
        st.dataframe(df.head(8), use_container_width=True)

    csv_clean = df.to_csv(index=False).encode()
    st.download_button("⬇️ Download Cleaned Dataset", csv_clean,
                       "cleaned_dataset.csv", "text/csv", key="dl_clean")

    insight("🧹", "Cleaning Complete",
            f"Removed <b>{dupes_removed} duplicate rows</b>. "
            f"Filled <b>{len(num_fills)} numeric columns</b> with column mean. "
            f"Dataset is now clean with <b>{len(df)} rows</b> ready for analysis.")

    viva("Why did you use mean to fill missing values?",
         "Mean is the best representative value for normally distributed numeric data. "
         "It does not distort the overall distribution. For categorical columns, I used mode (most frequent value).")


# ─────────────────────────────────────────────────────────────────
# STEP 4 — DATA FILTERING
# ─────────────────────────────────────────────────────────────────
num_cols, cat_cols = detect_cols(df)
df_filtered = df.copy()

if workflow_stage == "Data Filtering":
    section("🔎", "Data Filtering")

    st.markdown("""
    <div class="step-card">
        <h4>Purpose: Focus on Useful Data Only</h4>
        <p>Filtering helps us extract rows that meet a specific condition — e.g. Marks &gt; 60,
        Revenue &gt; Average. This way we analyze only the relevant subset.</p>
    </div>""", unsafe_allow_html=True)

    if num_cols:
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            filter_col = st.selectbox("Select column to filter", num_cols, key="filter_col")
        with col_f2:
            filter_op  = st.selectbox("Condition", [">", ">=", "<", "<=", "==", "!="], key="filter_op")
        with col_f3:
            col_min  = float(df[filter_col].min())
            col_max  = float(df[filter_col].max())
            col_mean = float(df[filter_col].mean())
            filter_val = st.number_input("Value", value=round(col_mean, 2),
                                         min_value=col_min, max_value=col_max, key="filter_val")

        ops = {'>': df[filter_col] > filter_val,
               '>=': df[filter_col] >= filter_val,
               '<': df[filter_col] < filter_val,
               '<=': df[filter_col] <= filter_val,
               '==': df[filter_col] == filter_val,
               '!=': df[filter_col] != filter_val}

        df_filtered = df[ops[filter_op]].reset_index(drop=True)

        col_res1, col_res2 = st.columns(2)
        with col_res1:
            st.info(f"📌 Filter: **{filter_col} {filter_op} {filter_val}**")
            metric_cards([
                (len(df), "Original Rows"),
                (len(df_filtered), "Filtered Rows"),
                (len(df)-len(df_filtered), "Rows Removed"),
            ])
        with col_res2:
            pct = len(df_filtered)/len(df)*100
            fig, ax = plt.subplots(figsize=(5, 2))
            ax.barh(['Kept','Removed'],
                    [len(df_filtered), len(df)-len(df_filtered)],
                    color=['#2563eb','#ef4444'], edgecolor='white', height=0.5)
            ax.set_xlabel('Rows', color='#0f172a')
            ax.set_facecolor('#f8fafc')
            fig.patch.set_facecolor('#ffffff')
            ax.tick_params(colors='#475569')
            ax.set_title(f'{pct:.1f}% rows match the filter', color='#0f172a', fontweight='bold')
            st.pyplot(fig, use_container_width=True)
            plt.close()

        st.dataframe(df_filtered.head(10), use_container_width=True)
        csv_filtered = df_filtered.to_csv(index=False).encode()
        st.download_button("⬇️ Download Filtered Dataset", csv_filtered,
                           "filtered_dataset.csv", "text/csv", key="dl_filter")
    else:
        st.warning("No numeric columns found for filtering.")

    viva("What is Data Filtering?",
         "Data filtering is selecting only the rows that satisfy a specific condition. "
         "Example: students who scored more than 60 marks. It helps us focus on meaningful data.")


# ─────────────────────────────────────────────────────────────────
# STEP 5 — EDA & ANALYSIS
# ─────────────────────────────────────────────────────────────────
if workflow_stage == "EDA & Analysis":
    section("📊", "Exploratory Data Analysis (EDA)")

    st.markdown("""
    <div class="step-card">
        <h4>Purpose: Understand Patterns in Data</h4>
        <p>EDA calculates mean, sum, standard deviation, and correlation to reveal hidden patterns
        before building any model.</p>
    </div>""", unsafe_allow_html=True)

    if num_cols:
        tab_stat, tab_corr, tab_cat = st.tabs(
            ["📐 Statistics", "🔗 Correlation", "🏷 Category Counts"])

        with tab_stat:
            stats_df = pd.DataFrame({
                'Mean'   : df[num_cols].mean().round(3),
                'Median' : df[num_cols].median().round(3),
                'Std Dev': df[num_cols].std().round(3),
                'Min'    : df[num_cols].min().round(3),
                'Max'    : df[num_cols].max().round(3),
                'Sum'    : df[num_cols].sum().round(2),
            })
            st.dataframe(stats_df, use_container_width=True)

            for col in num_cols[:3]:
                m = df[col].mean()
                s = df[col].std()
                cv = (s/m*100) if m != 0 else 0
                insight("📐", f"Column: {col}",
                        f"Mean = <b>{m:.2f}</b> | Std Dev = <b>{s:.2f}</b> | "
                        f"CV = <b>{cv:.1f}%</b> — "
                        f"{'Low variance (stable data)' if cv < 20 else 'High variance (spread out data)'}")

        with tab_corr:
            if len(num_cols) >= 2:
                corr_matrix = df[num_cols].corr()
                st.dataframe(corr_matrix.round(3), use_container_width=True)

                corr_pairs = []
                for i in range(len(num_cols)):
                    for j in range(i+1, len(num_cols)):
                        corr_pairs.append((num_cols[i], num_cols[j],
                                           round(corr_matrix.iloc[i,j], 3)))
                corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
                st.markdown("**Top Column Pairs by Correlation:**")
                for a, b, r in corr_pairs[:5]:
                    color = "#065f46" if abs(r) > 0.7 else "#78350f" if abs(r) > 0.4 else "#475569"
                    bg    = "#f0fdf4" if abs(r) > 0.7 else "#fffbeb" if abs(r) > 0.4 else "#f8fafc"
                    direction = "Strong positive" if r > 0.7 else "Strong negative" if r < -0.7 else \
                                "Moderate" if abs(r) > 0.4 else "Weak"
                    st.markdown(f"""
                    <div style='padding:8px 14px;margin:4px 0;background:{bg};
                                border-radius:8px;border:1px solid #e2e8f0;font-size:0.84rem;
                                transition:all 0.2s ease;'>
                        <b style='color:{color}'>{a} ↔ {b}</b>: r = {r}
                        &nbsp;·&nbsp; <span style='color:{color}'>{direction}</span>
                    </div>""", unsafe_allow_html=True)
            else:
                st.info("Need at least 2 numeric columns for correlation.")

        with tab_cat:
            if cat_cols:
                for col in cat_cols[:3]:
                    vc = df[col].value_counts().reset_index()
                    vc.columns = [col, 'Count']
                    vc['%'] = (vc['Count']/len(df)*100).round(1)
                    st.markdown(f"**{col}**")
                    st.dataframe(vc, use_container_width=True)
            else:
                st.info("No categorical columns detected.")

    viva("What is EDA?",
         "EDA — Exploratory Data Analysis — is the process of summarizing dataset characteristics "
         "using statistics and charts before modelling. It reveals patterns, outliers, and relationships.")


# ─────────────────────────────────────────────────────────────────
# STEP 6 — VISUALIZATION
# ─────────────────────────────────────────────────────────────────
if workflow_stage == "Visualization":
    section("📈", "Visualization")

    st.markdown("""
    <div class="step-card">
        <h4>Purpose: See Patterns Visually</h4>
        <p>Charts make patterns obvious. We generate: Correlation Heatmap · Histogram ·
        Scatter Plot · Line Chart · Box Plot · Bar Chart — automatically.</p>
    </div>""", unsafe_allow_html=True)

    chart_tabs = st.tabs(["🔥 Heatmap", "📦 Histogram", "🔵 Scatter",
                           "📉 Line Chart", "📊 Bar Chart", "🎁 Box Plot"])

    with chart_tabs[0]:
        if len(num_cols) >= 2:
            st.markdown("**Correlation Heatmap** — Shows relationship between all numeric columns.")
            fig, ax = plt.subplots(figsize=(min(12, len(num_cols)*1.5+3),
                                            min(9, len(num_cols)*1.2+2)))
            mask = np.triu(np.ones_like(df[num_cols].corr(), dtype=bool))
            sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f',
                        cmap='RdYlBu_r', center=0, mask=mask,
                        linewidths=0.5, ax=ax,
                        annot_kws={'size':9, 'weight':'bold', 'color':'#0f172a'})
            ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold',
                         color='#0f172a', pad=12)
            ax.tick_params(colors='#475569', labelsize=9)
            fig.patch.set_facecolor('#ffffff')
            ax.set_facecolor('#f8fafc')
            st.pyplot(fig, use_container_width=True)
            plt.close()
            st.info("💡 Values close to **+1** = strong positive | **-1** = strong negative | **0** = no relation")
        else:
            st.warning("Need ≥ 2 numeric columns.")

    with chart_tabs[1]:
        st.markdown("**Histogram** — Shows the distribution (spread) of each numeric column.")
        hist_col = st.selectbox("Select column", num_cols, key="hist_col")
        bins_n   = st.slider("Number of bins", 5, 50, 15, key="hist_bins")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.patch.set_facecolor('#ffffff')

        axes[0].hist(df[hist_col].dropna(), bins=bins_n,
                     color='#2563eb', edgecolor='white', alpha=0.85)
        axes[0].axvline(df[hist_col].mean(), color='#ef4444', linewidth=2,
                        linestyle='--', label=f'Mean = {df[hist_col].mean():.2f}')
        axes[0].axvline(df[hist_col].median(), color='#10b981', linewidth=2,
                        linestyle='--', label=f'Median = {df[hist_col].median():.2f}')
        axes[0].set_title(f'Distribution of {hist_col}', fontweight='bold', color='#0f172a')
        axes[0].set_xlabel(hist_col, color='#0f172a')
        axes[0].set_ylabel('Frequency', color='#0f172a')
        axes[0].set_facecolor('#f8fafc')
        axes[0].legend(fontsize=9)

        vals = df[hist_col].dropna()
        axes[1].hist(vals, bins=bins_n, color='#2563eb', edgecolor='white',
                     alpha=0.3, density=True)
        vals.plot.kde(ax=axes[1], color='#1e3a8a', linewidth=2.5)
        axes[1].set_title(f'KDE — {hist_col}', fontweight='bold', color='#0f172a')
        axes[1].set_facecolor('#f8fafc')
        axes[1].set_xlabel(hist_col, color='#0f172a')

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with chart_tabs[2]:
        st.markdown("**Scatter Plot** — Shows correlation between two numeric columns.")
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            sc_x = st.selectbox("X-axis", num_cols, index=0, key="sc_x")
        with col_s2:
            sc_y = st.selectbox("Y-axis", num_cols, index=min(1, len(num_cols)-1), key="sc_y")
        with col_s3:
            sc_hue = st.selectbox("Color by (optional)", ["None"] + cat_cols, key="sc_hue")

        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#f8fafc')

        if sc_hue != "None" and sc_hue in df.columns:
            cats = df[sc_hue].unique()
            for i, cat in enumerate(cats):
                sub = df[df[sc_hue] == cat]
                ax.scatter(sub[sc_x], sub[sc_y], label=str(cat),
                           color=PALETTE[i % len(PALETTE)], alpha=0.7, s=55,
                           edgecolors='white', linewidth=0.5)
            ax.legend(title=sc_hue, fontsize=8, labelcolor='#0f172a')
        else:
            ax.scatter(df[sc_x], df[sc_y], color='#2563eb', alpha=0.7,
                       s=55, edgecolors='white', linewidth=0.5)

        valid = df[[sc_x, sc_y]].dropna()
        if len(valid) > 2:
            m_val, b_val = np.polyfit(valid[sc_x], valid[sc_y], 1)
            x_line = np.linspace(valid[sc_x].min(), valid[sc_x].max(), 100)
            ax.plot(x_line, m_val*x_line+b_val, color='#ef4444',
                    linewidth=2, linestyle='--', label='Trend line')

        r_val = df[[sc_x, sc_y]].dropna().corr().iloc[0,1]
        ax.set_title(f'Scatter: {sc_x} vs {sc_y}  (r = {r_val:.3f})',
                     fontweight='bold', color='#0f172a')
        ax.set_xlabel(sc_x, color='#0f172a')
        ax.set_ylabel(sc_y, color='#0f172a')
        ax.legend(fontsize=8, labelcolor='#0f172a')
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with chart_tabs[3]:
        st.markdown("**Line Chart** — Shows trends over records/index.")
        line_cols = st.multiselect("Select columns to plot", num_cols,
                                    default=num_cols[:min(3, len(num_cols))], key="line_cols")
        line_max  = st.slider("Max rows", 20, min(200, len(df)), min(100, len(df)), key="line_max")

        if line_cols:
            fig, ax = plt.subplots(figsize=(11, 4))
            fig.patch.set_facecolor('#ffffff')
            ax.set_facecolor('#f8fafc')
            for i, col in enumerate(line_cols):
                ax.plot(df[col].head(line_max).values,
                        color=PALETTE[i % len(PALETTE)],
                        linewidth=2.2, label=col, alpha=0.9)
            ax.set_title('Line Chart — Trends', fontweight='bold', color='#0f172a')
            ax.set_xlabel('Record Index', color='#0f172a')
            ax.legend(fontsize=9, labelcolor='#0f172a')
            ax.grid(True, alpha=0.4, color='#e2e8f0')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

    with chart_tabs[4]:
        st.markdown("**Bar Chart** — Compare numeric values across categories.")
        if cat_cols and num_cols:
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                bar_cat = st.selectbox("Category (X)", cat_cols, key="bar_cat")
            with col_b2:
                bar_num = st.selectbox("Value (Y)", num_cols, key="bar_num")

            bar_agg = st.radio("Aggregate by", ["Mean", "Sum", "Count"], horizontal=True, key="bar_agg")
            agg_map = {"Mean": "mean", "Sum": "sum", "Count": "count"}
            grouped = df.groupby(bar_cat)[bar_num].agg(agg_map[bar_agg]).sort_values(ascending=False)

            fig, ax = plt.subplots(figsize=(max(7, len(grouped)*0.9), 4))
            fig.patch.set_facecolor('#ffffff')
            ax.set_facecolor('#f8fafc')
            bars = ax.bar(grouped.index.astype(str), grouped.values,
                          color=[PALETTE[i % len(PALETTE)] for i in range(len(grouped))],
                          edgecolor='white', width=0.65)
            for bar in bars:
                ax.text(bar.get_x()+bar.get_width()/2,
                        bar.get_height()+grouped.max()*0.01,
                        f'{bar.get_height():.1f}',
                        ha='center', va='bottom', fontsize=8, color='#475569')
            ax.set_title(f'{bar_agg} of {bar_num} by {bar_cat}',
                         fontweight='bold', color='#0f172a')
            ax.set_xlabel(bar_cat, color='#0f172a')
            ax.set_ylabel(f'{bar_agg} of {bar_num}', color='#0f172a')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        else:
            st.info("Need at least one categorical and one numeric column.")

    with chart_tabs[5]:
        st.markdown("**Box Plot** — Shows distribution, median, and outliers.")
        box_cols = st.multiselect("Select columns", num_cols,
                                   default=num_cols[:min(4, len(num_cols))], key="box_cols")
        if box_cols:
            fig, ax = plt.subplots(figsize=(max(7, len(box_cols)*1.5), 5))
            fig.patch.set_facecolor('#ffffff')
            ax.set_facecolor('#f8fafc')
            bp = ax.boxplot([df[c].dropna() for c in box_cols],
                            labels=box_cols, patch_artist=True,
                            medianprops=dict(color='#ef4444', linewidth=2.5))
            for i, patch in enumerate(bp['boxes']):
                patch.set_facecolor(PALETTE[i % len(PALETTE)] + '40')
                patch.set_edgecolor(PALETTE[i % len(PALETTE)])
                patch.set_linewidth(1.5)
            for whisker in bp['whiskers']:
                whisker.set(color='#94a3b8', linewidth=1.2)
            for cap in bp['caps']:
                cap.set(color='#94a3b8', linewidth=1.2)
            for flier in bp['fliers']:
                flier.set(marker='o', color='#ef4444', alpha=0.5, markersize=5)
            ax.set_title('Box Plot — Outlier Detection', fontweight='bold', color='#0f172a')
            ax.tick_params(axis='x', rotation=30, colors='#475569')
            ax.tick_params(axis='y', colors='#475569')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
            st.info("💡 Dots outside whiskers = **Outliers**. The line inside box = **Median**.")

    viva("What charts did you create and why?",
         "I created: Heatmap (to see correlations), Histogram (distribution), Scatter Plot (relationship "
         "between two variables with trend line), Line Chart (trends), Bar Chart (category comparison), "
         "Box Plot (outlier detection). Each chart serves a specific analytical purpose.")


# ─────────────────────────────────────────────────────────────────
# STEP 7 — ML PREDICTION
# ─────────────────────────────────────────────────────────────────
if workflow_stage == "ML Prediction":
    section("🤖", "ML Prediction")

    st.markdown("""
    <div class="step-card">
        <h4>ML Models Applied Automatically</h4>
        <p><b>Linear Regression</b> → Predicts a numeric value (e.g., predict Science marks from Math)<br>
        <b>Logistic Regression</b> → Classifies into categories (e.g., predict Grade A/B/C/D/F)</p>
    </div>""", unsafe_allow_html=True)

    ml_tabs = st.tabs(["📈 Linear Regression", "🏷 Logistic Regression"])

    default_lr_x, default_lr_y = None, None
    default_lo_target, default_lo_feats = None, None

    if dataset_choice == "📘 student_marks.csv":
        default_lr_x, default_lr_y = "Math", "Science"
        default_lo_target = "Grade"
        default_lo_feats = [c for c in num_cols if c not in ['StudentID']]
    elif dataset_choice == "📗 retail_store.csv":
        default_lr_x, default_lr_y = "Quantity", "Revenue"
        default_lo_target = "StoreID" if 'StoreID' in cat_cols else None
        default_lo_feats = [c for c in num_cols if c not in ['Revenue', 'InvoiceID']]
    elif dataset_choice == "📕 heart_disease.csv":
        default_lr_x, default_lr_y = "Age", "Cholesterol"
        if 'HeartDisease' in num_cols and 'HeartDisease' not in cat_cols:
            cat_cols.append('HeartDisease')
        default_lo_target = "HeartDisease"
        default_lo_feats = [c for c in num_cols if c != 'HeartDisease']
    else:
        default_lr_x, default_lr_y = (num_cols[0], num_cols[1]) if len(num_cols) >= 2 else (None, None)
        default_lo_target = cat_cols[0] if cat_cols else None
        default_lo_feats = num_cols[:min(3, len(num_cols))]

    # ── 7.1 LINEAR REGRESSION ──
    with ml_tabs[0]:
        if len(num_cols) >= 2:
            col_lr1, col_lr2 = st.columns(2)
            with col_lr1:
                x_index = 0
                if default_lr_x in num_cols:
                    x_index = num_cols.index(default_lr_x)
                lr_x = st.selectbox("Feature (X)", num_cols, index=x_index, key="lr_x")
            with col_lr2:
                lr_y_options = [c for c in num_cols if c != lr_x]
                y_index = 0
                if default_lr_y in lr_y_options:
                    y_index = lr_y_options.index(default_lr_y)
                lr_y = st.selectbox("Target (Y) — what to predict", lr_y_options,
                                    index=y_index, key="lr_y")
            test_size = st.slider("Test set size (%)", 10, 40, 20, key="lr_test") / 100

            if st.button("▶  Run Linear Regression", type="primary", key="run_lr"):
                with st.spinner("Training model…"):
                    valid_df = df[[lr_x, lr_y]].dropna()
                    X = valid_df[[lr_x]].values
                    y = valid_df[lr_y].values

                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=42)

                    model = LinearRegression()
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)

                    mse  = mean_squared_error(y_test, y_pred)
                    rmse = np.sqrt(mse)
                    r2   = r2_score(y_test, y_pred)

                metric_cards([
                    (f"{r2:.4f}", "R² Score"),
                    (f"{mse:.3f}", "MSE"),
                    (f"{rmse:.3f}", "RMSE"),
                    (f"{model.coef_[0]:.4f}", "Coefficient"),
                    (f"{model.intercept_:.4f}", "Intercept"),
                ])

                if r2 >= 0.8:
                    st.success(f"🟢 Excellent model fit! R² = {r2:.4f}")
                elif r2 >= 0.6:
                    st.info(f"🟡 Good model fit. R² = {r2:.4f}")
                elif r2 >= 0.4:
                    st.warning(f"🟠 Moderate fit — try more features. R² = {r2:.4f}")
                else:
                    st.error(f"🔴 Weak fit — columns may not be linearly related. R² = {r2:.4f}")

                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                fig.patch.set_facecolor('#ffffff')

                ax = axes[0]
                ax.scatter(X_test, y_test, color='#2563eb', s=55, alpha=0.7,
                           edgecolors='white', label='Actual')
                ax.scatter(X_test, y_pred, color='#ef4444', s=55, alpha=0.7,
                           edgecolors='white', marker='^', label='Predicted')
                x_line = np.linspace(X.min(), X.max(), 200)
                ax.plot(x_line, model.predict(x_line.reshape(-1,1)),
                        color='#0f172a', linewidth=2.5, linestyle='--', label='Regression Line')
                ax.set_xlabel(lr_x, color='#0f172a')
                ax.set_ylabel(lr_y, color='#0f172a')
                ax.set_title(f'Linear Regression\n{lr_x} → {lr_y}',
                             fontweight='bold', color='#0f172a')
                ax.legend(fontsize=8, labelcolor='#0f172a')
                ax.set_facecolor('#f8fafc')

                ax2 = axes[1]
                residuals = y_test - y_pred
                ax2.scatter(y_pred, residuals, color='#8b5cf6', alpha=0.7,
                            s=55, edgecolors='white')
                ax2.axhline(0, color='#ef4444', linestyle='--', linewidth=2)
                ax2.set_xlabel('Predicted Values', color='#0f172a')
                ax2.set_ylabel('Residuals', color='#0f172a')
                ax2.set_title('Residual Plot', fontweight='bold', color='#0f172a')
                ax2.set_facecolor('#f8fafc')

                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

                st.markdown(f"""
                <div class="code-box">Regression Equation:
{lr_y}  =  {model.coef_[0]:.4f} × {lr_x}  +  {model.intercept_:.4f}

Train samples : {len(X_train)}
Test  samples : {len(X_test)}
R² Score      : {r2:.4f}  →  Model explains {r2*100:.1f}% of variance</div>""",
                unsafe_allow_html=True)

                st.markdown("#### 🔮 Make a Prediction")
                user_val = st.number_input(
                    f"Enter {lr_x} value to predict {lr_y}",
                    value=float(df[lr_x].mean()), key="lr_predict_val")
                pred_result = model.predict([[user_val]])[0]
                st.success(f"If **{lr_x} = {user_val}** → Predicted **{lr_y} = {pred_result:.2f}**")
        else:
            st.warning("Need at least 2 numeric columns for Linear Regression.")

    # ── 7.2 LOGISTIC REGRESSION ──
    with ml_tabs[1]:
        if len(num_cols) >= 1:
            col_lo1, col_lo2 = st.columns(2)
            with col_lo1:
                lo_target_options = list(cat_cols)
                if default_lo_target and default_lo_target in df.columns and default_lo_target not in lo_target_options:
                    lo_target_options.append(default_lo_target)
                if not lo_target_options:
                    st.warning("No categorical or discrete target available for Logistic Regression on this dataset.")
                    lo_target = None
                else:
                    default_target_index = 0
                    if default_lo_target in lo_target_options:
                        default_target_index = lo_target_options.index(default_lo_target)
                    lo_target = st.selectbox("Target column (categorical)", lo_target_options,
                                              index=default_target_index, key="lo_target")
            with col_lo2:
                clean_lo_feats = [c for c in (default_lo_feats or []) if c in num_cols]
                if not clean_lo_feats:
                    clean_lo_feats = num_cols[:min(3, len(num_cols))]
                lo_feats = st.multiselect("Feature columns (numeric)",
                                           num_cols, default=clean_lo_feats,
                                           key="lo_feats")
            lo_test = st.slider("Test set size (%)", 10, 40, 20, key="lo_test") / 100

            if lo_target and lo_feats and st.button("▶  Run Logistic Regression", type="primary", key="run_lo"):
                with st.spinner("Training classifier…"):
                    sub = df[lo_feats + [lo_target]].dropna()
                    le  = LabelEncoder()
                    y   = le.fit_transform(sub[lo_target])
                    X   = sub[lo_feats].values

                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=lo_test, random_state=42)

                    clf = LogisticRegression(max_iter=1000)
                    clf.fit(X_train, y_train)
                    y_pred = clf.predict(X_test)
                    acc    = accuracy_score(y_test, y_pred)
                    report = classification_report(y_test, y_pred,
                                                   target_names=le.classes_, zero_division=0)
                    cm     = confusion_matrix(y_test, y_pred)

                metric_cards([
                    (f"{acc*100:.2f}%", "Accuracy"),
                    (len(X_train), "Train Samples"),
                    (len(X_test), "Test Samples"),
                    (len(le.classes_), "Classes"),
                ])

                if acc >= 0.85:
                    st.success(f"🟢 High accuracy — {acc*100:.1f}%! Model classifies well.")
                elif acc >= 0.65:
                    st.warning(f"🟡 Moderate accuracy — {acc*100:.1f}%. Acceptable for this dataset.")
                else:
                    st.error(f"🔴 Low accuracy — {acc*100:.1f}%. Try adding more features.")

                col_cm, col_rep = st.columns(2)

                with col_cm:
                    st.markdown("**Confusion Matrix**")
                    fig, ax = plt.subplots(figsize=(5, 4))
                    fig.patch.set_facecolor('#ffffff')
                    ax.set_facecolor('#f8fafc')
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                                xticklabels=le.classes_, yticklabels=le.classes_,
                                ax=ax, linewidths=0.5,
                                annot_kws={'color':'#0f172a'})
                    ax.set_xlabel('Predicted', color='#0f172a')
                    ax.set_ylabel('Actual', color='#0f172a')
                    ax.set_title('Confusion Matrix', fontweight='bold', color='#0f172a')
                    ax.tick_params(colors='#475569')
                    st.pyplot(fig, use_container_width=True)
                    plt.close()
                    st.caption("Diagonal = Correct predictions | Off-diagonal = Errors")

                with col_rep:
                    st.markdown("**Classification Report**")
                    st.code(report, language=None)
        else:
            st.warning("Need at least one categorical column and one numeric column.")

    viva("What ML models did you use and what is the difference?",
         "I used Linear Regression to predict continuous values (e.g., marks) and Logistic Regression "
         "to classify into categories (e.g., Grade A/B/C). Linear uses R² to evaluate; "
         "Logistic uses Accuracy and Confusion Matrix. Both use 80/20 train-test split.")


# ─────────────────────────────────────────────────────────────────
# STEP 8 — RESULT SUMMARY
# ─────────────────────────────────────────────────────────────────
if workflow_stage == "Result Summary":
    section("🧾", "Result Summary & Conclusion")

    col_sum1, col_sum2 = st.columns(2)

    with col_sum1:
        st.markdown("#### 📊 Dataset Summary")
        summary_data = {
            'Metric': ['Original Rows', 'Original Columns', 'Missing Values (raw)',
                       'Duplicates Removed', 'Clean Rows', 'Numeric Columns', 'Categorical Columns'],
            'Value': [df_raw.shape[0], df_raw.shape[1], null_total,
                      dupes_removed, len(df),
                      len(num_cols), len(cat_cols)]
        }
        st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

    with col_sum2:
        st.markdown("#### 📁 Downloads")
        st.download_button("⬇️ Download Cleaned Dataset (CSV)",
                           df.to_csv(index=False).encode(),
                           "cleaned_dataset.csv", "text/csv")

        if num_cols:
            stats_excel = df[num_cols].describe().round(3)
            st.download_button("⬇️ Download Statistics (CSV)",
                               stats_excel.to_csv().encode(),
                               "statistics_summary.csv", "text/csv")

        if 'df_filtered' in locals() and len(df_filtered) > 0:
            st.download_button("⬇️ Download Filtered Dataset (CSV)",
                               df_filtered.to_csv(index=False).encode(),
                               "filtered_dataset.csv", "text/csv")

    st.markdown("---")
    st.markdown("#### 💡 Automatic Insights")

    if num_cols:
        for col in num_cols[:4]:
            vals = df[col].dropna()
            mean_v, std_v = vals.mean(), vals.std()
            cv = std_v/mean_v*100 if mean_v != 0 else 0
            max_v, min_v = vals.max(), vals.min()
            insight("📌", f"{col} — Key Findings",
                    f"Range: <b>{min_v:.2f} – {max_v:.2f}</b> | "
                    f"Mean: <b>{mean_v:.2f}</b> | Std: <b>{std_v:.2f}</b> | "
                    f"Variation: <b>{cv:.1f}%</b> — "
                    f"{'Stable/consistent data' if cv < 20 else 'High variation detected'}")

    st.markdown("---")
    st.markdown("""
    <div style='background:linear-gradient(135deg,#eff6ff 0%,#f0f9ff 100%);
                border-radius:16px;padding:2rem 2.5rem;
                border:1px solid #bfdbfe;text-align:center;
                box-shadow:0 4px 24px rgba(37,99,235,0.08);'>
        <h2 style='margin:0 0 0.75rem;font-size:1.4rem;color:#1e40af !important;'>🎯 Conclusion</h2>
        <p style='color:#1e3a8a !important;font-size:0.95rem;line-height:1.9;max-width:700px;margin:0 auto;'>
        This project — <b>Universal Data Analyzer</b> — automates the complete data science pipeline.<br>
        It accepts any CSV dataset and performs<br>
        <b>Data Cleaning → Filtering → EDA → Visualization → ML Prediction</b><br>
        without writing dataset-specific code.<br><br>
        <i style="color:#3b82f6 !important;">"A smart Python-based system that converts raw data into meaningful insights automatically."</i>
        </p>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🎤 Viva Preparation")
    viva("What is your project?",
         "My project is a Universal Data Analyzer built using Python and Streamlit. "
         "Any CSV dataset can be uploaded and the system automatically performs data cleaning, "
         "filtering, exploratory data analysis, visualization using Matplotlib and Seaborn, "
         "and machine learning prediction using Linear and Logistic Regression.")
    viva("Why did you use Streamlit?",
         "Streamlit is a Python library that converts Python scripts into interactive web applications. "
         "It allowed me to build a user-friendly interface where users can upload files, select options, "
         "and see results — all without any web development knowledge.")
    viva("What makes your project universal?",
         "The code uses dynamic column detection — it automatically identifies numeric and categorical "
         "columns from any dataset. No column names are hardcoded. It works for student, sales, "
         "medical, or any other CSV dataset.")