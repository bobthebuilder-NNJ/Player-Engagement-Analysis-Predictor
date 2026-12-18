"""Player Intelligence — a Streamlit dashboard for player engagement analysis.

Run from the folder containing this file:
    py -m streamlit run player_intelligence.py

Upload your original gaming behaviour CSV in the app. A pre-trained model is not
required. CatBoost is optional; the other models run using scikit-learn.
"""
from html import escape
import hashlib
import importlib.util
import pickle
import re
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Player Intelligence | Engagement Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ENGAGEMENT_ORDER = ["Low", "Medium", "High"]
TARGET = "EngagementLevel"
ID_COLUMNS = ["PlayerID", "ID"]

st.markdown("""
<style>
:root {
    --ink: #172438;
    --muted: #65748a;
    --surface: #f4f6fa;
    --line: #e0e5ee;
    --accent: #2858d9;
    --nav: #14213a;
    --white: #fff;
}
.stApp, [data-testid="stAppViewContainer"] {
    background: var(--surface) !important;
    color: var(--ink);
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 1450px !important;
    padding: 2.9rem 2.6rem 2.1rem !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--ink); letter-spacing: -.035em; font-weight: 700; }
.stApp [data-testid="stMarkdownContainer"] p { color: var(--ink); }
.stApp [data-testid="stCaptionContainer"] p { color: var(--muted); font-size: .83rem; }
[data-testid="stVerticalBlock"] { gap: .9rem; }
[data-testid="stHorizontalBlock"] { gap: 1rem; align-items: stretch; }
[data-testid="stSidebar"] { background: var(--nav) !important; border-right: 1px solid #202e47; }
[data-testid="stSidebarContent"] { background: var(--nav) !important; }
[data-testid="stSidebarUserContent"] { padding: 1.6rem 1rem 1.5rem !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label p { color: #d3def1 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: .45rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: transparent; min-height: 48px; padding: .65rem .8rem;
    width: 100%; border-radius: 9px; border: 1px solid transparent;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: #233553; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: #2c4168; border-color: #405780;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p { color: white !important; font-weight: 650; }
[data-testid="stSidebar"] button { color: #d4e2fa !important; }
.side-brand { display: flex; gap: .75rem; align-items: center; padding: .3rem .3rem 1.5rem; }
.brand-mark {
    width: 39px; height: 39px; border-radius: 12px; background: #7294ff; flex-shrink: 0;
    display: flex; align-items: flex-end; justify-content: center; gap: 3px; padding-bottom: 10px;
}
.brand-mark i { display:block; width: 5px; border-radius: 2px; background: #172a54; height: 11px; }
.brand-mark i:nth-child(2) { height: 17px; }
.brand-mark i:nth-child(3) { height: 23px; }
.brand-title { font-size: 1.05rem; font-weight: 750; color: #f1f5ff; letter-spacing: -.025em; line-height: 1.3; }
.brand-subtitle { font-size: .72rem; color: #a9bedb; line-height: 1.4; }
.nav-label { font-size: .7rem; letter-spacing: .12em; text-transform: uppercase; font-weight: 700; color: #92a7c9; padding: .1rem .45rem; }
.side-status { background: #1e2f4e; border: 1px solid #314564; border-radius: 12px; padding: .9rem; }
.side-status h4 { color: #f0f5ff !important; font-size: .84rem; padding: 0; margin: 0 0 .45rem; letter-spacing: 0; }
.side-status-row { display:flex; align-items: flex-start; gap: .55rem; color: #b9cbe7; font-size: .79rem; margin: .65rem 0; line-height: 1.35; }
.side-status-row strong { color: #e8efff; font-weight: 600; display: block; overflow-wrap: anywhere; }
.indicator { flex: 0 0 8px; width: 8px; height: 8px; border-radius: 50%; background: #889ab7; margin-top: .25rem; }
.indicator.ready { background: #55d7b0; box-shadow: 0 0 0 3px #55d7b022; }
.side-foot { color: #9dafcd; font-size: .75rem; border-top: 1px solid #334565; padding: .8rem .2rem; line-height: 1.6; }
.page-header { display: flex; align-items: flex-start; justify-content: space-between; gap: 1.2rem; padding: .3rem 0 1.25rem; border-bottom: 1px solid var(--line); margin-bottom: .2rem; }
.page-header h1 { font-size: clamp(1.9rem, 3.5vw, 2.55rem); line-height: 1.15; margin: 0 0 .45rem; padding: 0; }
.page-header .subtitle { color: var(--muted); font-size: .93rem; line-height: 1.55; max-width: 730px; }
.page-state { border: 1px solid #dce5f4; background: #fff; color: #4e607a; font-size: .76rem; font-weight: 650; padding: .55rem .75rem; display: flex; align-items: center; gap: 7px; white-space: nowrap; border-radius: 8px; margin-top: .35rem; }
.page-state .indicator { margin-top: 0; }
.page-state .indicator.ready { background: #119974; box-shadow: none; }
.welcome {
    background: radial-gradient(ellipse at 100% 5%, #385b9d 0%, transparent 65%), linear-gradient(115deg, #14213a, #1d3764);
    border-radius: 17px; padding: 1.7rem 1.8rem; color: #fff;
    display: flex; align-items: center; justify-content: space-between; gap: 1.8rem;
}
.welcome h2 { color: white !important; font-size: 1.65rem; line-height: 1.25; margin: 0 0 .65rem; padding: 0; }
.welcome-copy { max-width: 610px; }
.welcome-desc { color: #d0def6; font-size: .91rem; line-height: 1.65; }
.workflow { display: grid; min-width: 190px; gap: .65rem; }
.workflow-row { display: flex; gap: .65rem; align-items: center; font-size: .85rem; color: #e4edff; }
.workflow-dot { width: .75rem; height: .75rem; border-radius: .25rem; background: #7294ff; flex-shrink: 0; }
.workflow-row:nth-child(2) .workflow-dot { background: #7adbc8; }
.workflow-row:nth-child(3) .workflow-dot { background: #d4baff; }
.kpi {
    background: #fff; border: 1px solid var(--line); border-radius: 13px; height: 100%;
    padding: 1.05rem 1.15rem; box-shadow: 0 3px 10px #17243805;
}
.kpi-label { color: #53637a; font-size: .78rem; font-weight: 650; line-height: 1.35; }
.kpi-value { font-size: clamp(1.35rem, 2.7vw, 2rem); font-weight: 730; color: #182947; letter-spacing: -.045em; line-height: 1.2; margin: .55rem 0 .25rem; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.kpi-hint { font-size: .74rem; color: #65748a; line-height: 1.35; margin-top: .35rem; }
.kpi-accent { height: 3px; width: 26px; background: #426ee8; border-radius: 2px; margin-bottom: .65rem; }
.panel { padding: 1.25rem 1.35rem; border: 1px solid var(--line); border-radius: 14px; background: #fff; height: 100%; box-shadow: 0 3px 10px #17243805; }
.panel-title { font-size: 1.07rem; font-weight: 700; color: var(--ink); letter-spacing: -.02em; line-height: 1.35; margin-bottom: .3rem; }
.panel-note { font-size: .79rem; line-height: 1.5; color: var(--muted); margin: .15rem 0 .9rem; }
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stForm"] {
    border-color: var(--line) !important; border-radius: 14px !important; background: #fff !important;
}
[data-testid="stForm"] { padding: 1.3rem !important; }
[data-testid="stVerticalBlockBorderWrapper"] > div { border-radius: 14px !important; }
[data-testid="stWidgetLabel"] p { color: #3b4d65 !important; font-size: .81rem; font-weight: 650; }
.stNumberInput [data-baseweb="input"], .stSelectbox [data-baseweb="select"] > div {
    background: #f8f9fc !important; border: 1px solid #dce3ee !important; border-radius: 8px !important; min-height: 42px;
    color: var(--ink) !important;
}
.stNumberInput input, .stSelectbox span, .stSelectbox input, .stSelectbox svg { color: var(--ink) !important; fill: currentColor; }
.stNumberInput button { background: #eaf0f8 !important; color: #425875 !important; }
.stNumberInput [data-baseweb="input"]:focus-within, .stSelectbox [data-baseweb="select"] > div:focus-within {
    border-color: #6387f2 !important; box-shadow: 0 0 0 2px #2858d912;
}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] [role="option"] { background: #fff !important; color: #172438 !important; }
[data-baseweb="popover"] [role="option"]:hover, [data-baseweb="popover"] [aria-selected="true"] { background: #e8eeff !important; color: #172438 !important; }
[data-testid="stFileUploaderDropzone"] { border: 1px dashed #bdcbe0 !important; border-radius: 10px; background: #f7f9fd !important; min-height: 105px; }
[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span { color: #50617a !important; }
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button, [data-testid="stFormSubmitButton"] button {
    border-radius: 8px !important; min-height: 43px; font-weight: 650; transition: background .15s ease;
}
[data-testid="stButton"] button[kind="secondary"], [data-testid="stDownloadButton"] button, [data-testid="stFileUploaderDropzone"] button {
    color: #274568 !important; background: #fff !important; border-color: #ccd8e9 !important;
}
button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: #2858d9 !important; border-color: #2858d9 !important; color: #fff !important;
}
button[kind="primary"] p { color: #fff !important; }
button[kind="primary"]:hover { background: #1b46bb !important; }
button:focus-visible { outline: 3px solid #93b6ff !important; outline-offset: 2px; }
[data-testid="stAlert"] { border-radius: 10px; }
[data-testid="stDataFrame"] { border: 1px solid #e4e9f0; border-radius: 9px; overflow: hidden; }
[data-testid="stExpander"] { border: 1px solid var(--line) !important; background: white; border-radius: 11px; }
[data-testid="stExpander"] summary { color: var(--ink) !important; }
.chart-row { margin: .9rem 0 1.2rem; }
.chart-label { display: flex; justify-content: space-between; gap: .7rem; align-items: baseline; font-size: .82rem; color: #455970; margin-bottom: .45rem; }
.chart-label strong { color: #24364e; font-variant-numeric: tabular-nums; text-align: right; }
.chart-track { background: #eef1f6; border-radius: 4px; overflow: hidden; height: 12px; }
.chart-fill { height: 100%; border-radius: 4px; }
.chart-meta { display:flex; gap:.8rem; flex-wrap:wrap; font-size:.72rem; color: var(--muted); padding-top:.65rem; border-top: 1px solid #edf0f5; }
.model-row { padding: .85rem 0; border-bottom: 1px solid #edf0f5; }
.model-row:last-child { border-bottom: 0; }
.model-name { display:flex; align-items:baseline; gap:.6rem; justify-content:space-between; color:#223752; font-size:.86rem; font-weight:700; margin-bottom:.5rem; overflow-wrap:anywhere; }
.model-best { font-size:.72rem; color:#09795f; background:#e9f9f3; padding:.22rem .45rem; border-radius:4px; font-weight:650; }
.model-labels { margin-top: .35rem; color:var(--muted); font-size: .74rem; display:flex; align-items:baseline; justify-content:space-between; gap:.5rem; }
.form-section { display:flex; align-items:center; gap:.55rem; color:#334967; font-size:.92rem; font-weight:700; margin:.4rem 0 .15rem; padding:.75rem 0 .25rem; border-top:1px solid #e9edf3; }
.form-section:first-child { border-top:0; }
.form-section-dot { height: .7rem; width: .7rem; border-radius: .2rem; background:#7595e9; }
.empty-panel { text-align:center; padding:2.2rem 1.1rem; border-radius:10px; background:#f7f9fd; border:1px dashed #d5deeb; margin:.8rem 0 .2rem; }
.empty-symbol { width:42px; height:42px; display:grid; place-items:center; margin:0 auto .85rem; border-radius:10px; background:#e7edff; color:#2858d9; font-size:1.2rem; font-weight:700; }
.empty-title { color:#263b57; font-size:.95rem; font-weight:700; margin-bottom:.4rem; }
.empty-text { color:#65748a; font-size:.82rem; line-height:1.5; }
.prediction-block { border-radius:10px; background:var(--tint); border:1px solid var(--tint-line); padding:1.1rem; margin:1rem 0 1.3rem; }
.prediction-kicker { color:#4a607b; font-size:.75rem; font-weight:600; }
.prediction-main { font-size:2.1rem; font-weight:750; color:var(--level); margin:.3rem 0; letter-spacing:-.04em; line-height:1.15; }
.prediction-confidence { display:flex; align-items:baseline; justify-content:space-between; gap:.7rem; margin-top:.8rem; padding-top:.75rem; border-top:1px solid var(--tint-line); color:#52677e; font-size:.75rem; }
.prediction-confidence strong { color:var(--level); font-size:1.35rem; font-variant-numeric:tabular-nums; }
.muted-footer { color:#64748a; border-top:1px solid var(--line); padding:1rem 0 .3rem; margin-top:1.25rem; font-size:.75rem; line-height:1.55; }
@media (max-width: 780px) {
    [data-testid="stMainBlockContainer"], .block-container { padding: 2.4rem 1.05rem 1.5rem !important; }
    .page-header, .welcome { flex-direction: column; align-items: flex-start; }
    .page-state { white-space: normal; }
    .welcome { padding: 1.3rem; }
    .workflow { width: 100%; }
    .panel, [data-testid="stForm"] { padding: 1rem !important; }
    .kpi { padding: .9rem 1rem; }
}
</style>
""", unsafe_allow_html=True)

LEVEL_STYLES = {
    "low": ("#10695d", "#eff9f6", "#d0ece4", "#36a495"),
    "medium": ("#2858c7", "#eef3ff", "#d4defa", "#5d7dea"),
    "high": ("#7352ad", "#f4effb", "#e5d9f6", "#9478d2"),
}
DEFAULT_STYLE = ("#3e5776", "#f1f5fa", "#dce5ef", "#718ba7")
PAGES = ["Overview & Data", "Train Models", "Predict a Player", "Bulk Prediction"]
PAGE_COPY = {
    "Overview & Data": ("Dataset overview", "Upload, inspect and understand the player behaviour data before training."),
    "Train Models": ("Model laboratory", "Train classification models and compare performance on held-out test data."),
    "Predict a Player": ("Player prediction", "Use the best trained model to estimate engagement for an individual player."),
    "Bulk Prediction": ("Batch analytics", "Generate engagement predictions and probabilities for multiple player records."),
}
PAGE_LABELS = {
    "Overview & Data": "Dataset overview",
    "Train Models": "Model laboratory",
    "Predict a Player": "Player prediction",
    "Bulk Prediction": "Batch analytics",
}

def html(markup):
    st.markdown("\n".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def panel_heading(title, description=None):
    html(f'<div class="panel-title">{escape(title)}</div>' +
         (f'<div class="panel-note">{escape(description)}</div>' if description else ""))


def kpi(label, value, hint="", color="#426ee8"):
    html(f'''<div class="kpi"><div class="kpi-accent" style="background:{color}"></div>
    <div class="kpi-label">{escape(str(label))}</div><div class="kpi-value">{escape(str(value))}</div>
    <div class="kpi-hint">{escape(str(hint))}</div></div>''')


def chart_bar(label, value_text, percent, color):
    percent = float(np.clip(percent, 0, 100)) if np.isfinite(percent) else 0.0
    return f'''<div class="chart-row">
    <div class="chart-label"><span>{escape(str(label))}</span><strong>{escape(str(value_text))}</strong></div>
    <div class="chart-track" role="progressbar" aria-label="{escape(str(label), quote=True)}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent:.2f}">
    <div class="chart-fill" style="width:{percent:.3f}%;background:{color}"></div></div></div>'''


def distribution_panel(counts, title="Engagement distribution"):
    counts = counts.reindex(ENGAGEMENT_ORDER, fill_value=0)
    total = int(counts.sum())
    rows = ""
    for label, count in counts.items():
        share = count / total * 100 if total else 0
        rows += chart_bar(label, f"{int(count):,} · {share:.1f}%", share, LEVEL_STYLES[label.lower()][3])
    html(f'''<div class="panel"><div class="panel-title">{escape(title)}</div>
    <div class="panel-note">Share of records in each engagement class</div>{rows}
    <div class="chart-meta">{total:,} records · {int((counts > 0).sum())} observed classes</div></div>''')


def empty_panel(title, detail):
    html(f'''<div class="empty-panel"><div class="empty-symbol" aria-hidden="true">▤</div>
    <div class="empty-title">{escape(title)}</div><div class="empty-text">{escape(detail)}</div></div>''')


def go_to(page):
    st.session_state.navigation = page


def render_header(page):
    title, description = PAGE_COPY[page]
    trained = st.session_state.get("trained", False)
    ready = st.session_state.get("data") is not None
    status = "Model ready" if trained else ("Dataset loaded" if ready else "Dataset required")
    indicator = "ready" if trained or ready else ""
    html(f'''<div class="page-header"><div><h1>{escape(title)}</h1>
    <div class="subtitle">{escape(description)}</div></div>
    <div class="page-state"><span class="indicator {indicator}"></span>{status}</div></div>''')


def sidebar_status():
    data = st.session_state.get("data")
    trained = st.session_state.get("trained", False)
    dataset = escape(str(st.session_state.get("data_name", "Dataset"))) if data is not None else "No CSV loaded"
    model = escape(str(st.session_state.get("best_name", "Trained model"))) if trained else "Not trained"
    detail = f"{len(data):,} records" if data is not None else "Upload in Dataset overview"
    model_detail = f"{st.session_state.results[st.session_state.best_name]['accuracy']:.1%} test accuracy" if trained else "Train in Model laboratory"
    html(f'''<div class="side-status"><h4>Workspace status</h4>
    <div class="side-status-row"><span class="indicator {'ready' if data is not None else ''}"></span><div><strong>{dataset}</strong>{detail}</div></div>
    <div class="side-status-row"><span class="indicator {'ready' if trained else ''}"></span><div><strong>{model}</strong>{model_detail}</div></div></div>''')


def render_result(label=None, probabilities=None):
    if label is None:
        html('''<div class="panel"><div class="panel-title">Prediction result</div>
        <div class="panel-note">Category and class probabilities</div>
        <div class="empty-panel"><div class="empty-symbol" aria-hidden="true">▥</div>
        <div class="empty-title">Awaiting player profile</div><div class="empty-text">Complete the inputs and select Predict engagement.</div></div></div>''')
        return
    label = str(label)
    probabilities = probabilities or []
    color, tint, line, _ = LEVEL_STYLES.get(label.lower(), DEFAULT_STYLE)
    confidence = next((p for name, p in probabilities if str(name) == label), None)
    confidence_html = (f'<div class="prediction-confidence">Predicted class probability<strong>{confidence:.1%}</strong></div>'
                       if confidence is not None else "")
    rows = "".join(chart_bar(name, f"{value:.1%}", value * 100,
                            LEVEL_STYLES.get(str(name).lower(), DEFAULT_STYLE)[3])
                   for name, value in probabilities)
    html(f'''<div class="panel"><div class="panel-title">Prediction result</div>
    <div class="panel-note">Model output for the submitted player profile</div>
    <div class="prediction-block" style="--level:{color};--tint:{tint};--tint-line:{line}">
    <div class="prediction-kicker">Predicted engagement</div>
    <div class="prediction-main">{escape(label)}</div>{confidence_html}</div>
    <div class="panel-title" style="font-size:.88rem">Class probabilities</div>{rows}
    <div class="chart-meta">Model estimates, not guaranteed outcomes.</div></div>''')


def title_for_feature(name):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(name)).replace("_", " ")


def feature_groups(features):
    groups = {"Player profile": [], "Game preferences": [], "Gameplay activity": [], "Other predictors": []}
    lookup = {
        "age": "Player profile", "gender": "Player profile", "location": "Player profile",
        "gamegenre": "Game preferences", "genre": "Game preferences",
        "gamedifficulty": "Game preferences", "difficulty": "Game preferences",
        "ingamepurchases": "Game preferences", "playtimehours": "Gameplay activity",
        "sessionsperweek": "Gameplay activity", "avgsessiondurationminutes": "Gameplay activity",
        "playerlevel": "Gameplay activity", "achievementsunlocked": "Gameplay activity",
    }
    for feature in features:
        key = re.sub(r"[^a-z0-9]", "", str(feature).lower())
        groups[lookup.get(key, "Other predictors")].append(feature)
    return [(title, group) for title, group in groups.items() if group]


def model_comparison_panel(summary, best_name):
    rows = ""
    for _, item in summary.iterrows():
        name, accuracy, auc = str(item["Model"]), float(item["Accuracy"]), float(item["Macro ROC-AUC (OvR)"])
        best_badge = '<span class="model-best">Highest accuracy</span>' if name == best_name else ""
        auc_text = "N/A" if np.isnan(auc) else f"{auc:.3f}"
        rows += f'''<div class="model-row"><div class="model-name"><span>{escape(name)}</span>{best_badge}</div>
        {chart_bar("Test accuracy", f"{accuracy:.1%}", 100 * accuracy, "#426ee8" if name == best_name else "#a0b2d7")}
        <div class="model-labels"><span>Macro ROC-AUC (OvR)</span><strong>{auc_text}</strong></div></div>'''
    html(f'''<div class="panel"><div class="panel-title">Model performance</div>
    <div class="panel-note">Model ranking by test accuracy</div>{rows}</div>''')


def confusion_figure(best):
    labels = [label for label in ENGAGEMENT_ORDER if label in best["classes"]]
    cm = confusion_matrix(best["y_test"], best["pred"], labels=labels)
    fig, ax = plt.subplots(figsize=(5.4, 3.7), facecolor="white")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
    ax.set_xticks(range(len(labels)), labels=labels, fontsize=9, color="#53637a")
    ax.set_yticks(range(len(labels)), labels=labels, fontsize=9, color="#53637a")
    ax.set_xlabel("Predicted class", fontsize=9, color="#53637a")
    ax.set_ylabel("Actual class", fontsize=9, color="#53637a")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_xticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                    fontsize=13, fontweight="semibold",
                    color="white" if cm[i,j] > cm.max()*.55 else "#172438")
    fig.tight_layout(pad=1.2)
    return fig


def normalize_target(series):
    """Normalize the notebook's text labels or its 1/2/3 ordinal labels."""
    mapping = {
        "low": "Low", "1": "Low", "1.0": "Low",
        "medium": "Medium", "med": "Medium", "2": "Medium", "2.0": "Medium",
        "high": "High", "3": "High", "3.0": "High",
    }
    return series.astype(str).str.strip().str.lower().map(mapping)


def load_and_validate(uploaded):
    data = pd.read_csv(uploaded)
    data.columns = data.columns.str.strip()
    if TARGET not in data.columns:
        raise ValueError(
            f"Target column '{TARGET}' was not found. "
            f"Available columns: {', '.join(data.columns)}"
        )
    data = data.dropna(subset=[TARGET]).copy()
    normalized = normalize_target(data[TARGET])
    unknown = sorted(set(data.loc[normalized.isna(), TARGET].astype(str)))
    if unknown:
        raise ValueError(
            "The EngagementLevel column must contain Low, Medium, High "
            "or ordinal values 1, 2, 3. Unrecognized values: "
            + ", ".join(unknown[:8])
        )
    data[TARGET] = normalized
    data = data[data[TARGET].isin(ENGAGEMENT_ORDER)].copy()
    if data[TARGET].nunique() < 2:
        raise ValueError("At least two engagement classes are needed to train a model.")
    return data


def build_preprocessor(X):
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]

    transformers = []
    if numeric:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipe, numeric))
    if categorical:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipe, categorical))

    if not transformers:
        raise ValueError("No usable predictor columns were found.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def candidate_models():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=350, random_state=42, class_weight="balanced",
            min_samples_leaf=2, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }


def train_all(data):
    excluded = [TARGET] + [c for c in ID_COLUMNS if c in data.columns]
    X = data.drop(columns=excluded).copy()
    y = data[TARGET].copy()

    # Drop columns with no usable values and constant columns.
    X = X.dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=False) > 1]
    if X.empty:
        raise ValueError("No usable predictor columns remain after removing ID/constant fields.")

    class_counts = y.value_counts()
    if class_counts.min() < 2:
        raise ValueError(
            "Each engagement class needs at least two records for a stratified split. "
            "Please upload a larger or more balanced dataset."
        )

    test_fraction = max(0.2, len(class_counts) / len(data))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_fraction, random_state=42, stratify=y
    )

    results = {}
    rows = []
    for name, estimator in candidate_models().items():
        pipe = Pipeline([
            ("preprocess", build_preprocessor(X_train)),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)
        accuracy = accuracy_score(y_test, pred)
        try:
            auc = roc_auc_score(
                y_test, proba, labels=pipe.named_steps["model"].classes_,
                multi_class="ovr", average="macro"
            )
        except Exception:
            auc = np.nan

        results[name] = {
            "pipeline": pipe,
            "accuracy": accuracy,
            "auc": auc,
            "y_test": y_test,
            "pred": pred,
            "proba": proba,
            "classes": list(pipe.named_steps["model"].classes_),
            "features": list(X.columns),
            "X_reference": X.copy(),
        }
        rows.append({"Model": name, "Accuracy": accuracy, "Macro ROC-AUC (OvR)": auc})

    # CatBoost is included when it is installed in the environment.
    try:
        from catboost import CatBoostClassifier
        cat_pipe = Pipeline([
            ("preprocess", build_preprocessor(X_train)),
            ("model", CatBoostClassifier(
                iterations=450, depth=6, learning_rate=0.05,
                loss_function="MultiClass", verbose=False, random_seed=42,
                allow_writing_files=False
            )),
        ])
        cat_pipe.fit(X_train, y_train)
        pred = cat_pipe.predict(X_test).reshape(-1)
        proba = cat_pipe.predict_proba(X_test)
        accuracy = accuracy_score(y_test, pred)
        try:
            auc = roc_auc_score(
                y_test, proba, labels=cat_pipe.named_steps["model"].classes_,
                multi_class="ovr", average="macro"
            )
        except Exception:
            auc = np.nan
        results["CatBoost"] = {
            "pipeline": cat_pipe, "accuracy": accuracy, "auc": auc,
            "y_test": y_test, "pred": pred, "proba": proba,
            "classes": list(cat_pipe.named_steps["model"].classes_),
            "features": list(X.columns), "X_reference": X.copy(),
        }
        rows.append({"Model": "CatBoost", "Accuracy": accuracy, "Macro ROC-AUC (OvR)": auc})
    except ImportError:
        pass
    except Exception as exc:
        st.warning(f"CatBoost could not be trained in this environment: {exc}")

    summary = pd.DataFrame(rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    best_name = summary.iloc[0]["Model"]
    return results, summary, best_name, X, y



# Interface state and data upload handling.
def accept_upload(upload):
    if upload is None:
        return
    try:
        digest = hashlib.sha256(upload.getvalue()).hexdigest()
        if st.session_state.get("data_key") != digest:
            data = load_and_validate(upload)
            st.session_state.data = data
            st.session_state.data_key = digest
            st.session_state.data_name = upload.name
            st.session_state.trained = False
            st.session_state.pop("last_prediction", None)
        st.success(f"{st.session_state.data_name} · {len(st.session_state.data):,} valid records loaded")
    except Exception as exc:
        st.error(str(exc))


def show_input(feature, series, widget_key):
    label = title_for_feature(feature)
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        median = float(series.median()) if series.notna().any() else 0.0
        minimum = float(series.min()) if series.notna().any() else 0.0
        maximum = float(series.max()) if series.notna().any() else max(1.0, median + 1)
        if minimum == maximum:
            maximum = minimum + 1.0
        # Retain integer inputs for integer-valued predictors, and decimals otherwise.
        if pd.api.types.is_integer_dtype(series):
            return st.number_input(label, min_value=int(minimum), max_value=int(maximum),
                                   value=int(min(max(median, minimum), maximum)), key=widget_key)
        return st.number_input(label, min_value=minimum, max_value=maximum,
                               value=min(max(median, minimum), maximum), key=widget_key)
    # Preserve the original category values, including boolean values.
    options = sorted(series.dropna().unique().tolist(), key=str)
    if not options:
        options = ["Unknown"]
    return st.selectbox(label, options, key=widget_key)


if "data" not in st.session_state:
    st.session_state.data = None
if "trained" not in st.session_state:
    st.session_state.trained = False

with st.sidebar:
    html('''<div class="side-brand"><div class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></div>
    <div><div class="brand-title">Player Intelligence</div><div class="brand-subtitle">Engagement analytics</div></div></div>''')
    html('<div class="nav-label">Workspace</div>')
    page = st.radio("Navigation", PAGES, format_func=lambda p: PAGE_LABELS[p],
                    key="navigation", label_visibility="collapsed")
    st.divider()
    side_slot = st.empty()
    html('<div class="side-foot">Target: EngagementLevel<br>Classes: Low · Medium · High</div>')

header_slot = st.empty()

if page == "Overview & Data":
    welcome_slot = st.empty()
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        with st.container(border=True):
            panel_heading("Training dataset", "Upload a CSV containing the EngagementLevel target column.")
            upload = st.file_uploader("Select dataset", type=["csv"], key="overview_upload",
                                      label_visibility="collapsed")
            accept_upload(upload)
    with right:
        with st.container(border=True):
            panel_heading("Dataset requirements")
            st.markdown("- CSV with predictor columns\n- EngagementLevel: Low, Medium, High or 1, 2, 3\n- Player ID fields excluded from training")
            st.caption("At least two records per represented class are required for training.")

    if st.session_state.data is None:
        with welcome_slot.container():
            html('''<div class="welcome"><div class="welcome-copy">
        <h2>Analyse your player engagement data</h2>
        <div class="welcome-desc">Start with your gaming behaviour CSV. Explore the class distribution,
        evaluate classification models, then predict engagement for individual players or batches.</div></div>
        <div class="workflow">
        <div class="workflow-row"><span class="workflow-dot"></span>Upload a dataset</div>
        <div class="workflow-row"><span class="workflow-dot"></span>Train and evaluate</div>
        <div class="workflow-row"><span class="workflow-dot"></span>Generate predictions</div>
        </div></div>''')

    if st.session_state.data is not None:
        data = st.session_state.data
        predictors = [x for x in data.columns if x not in [TARGET] + ID_COLUMNS]
        metrics = [
            ("Player records", f"{len(data):,}", "Valid target records", "#426ee8"),
            ("Predictor columns", len(predictors), "Before feature filtering", "#7890ba"),
            ("Engagement classes", data[TARGET].nunique(), "Observed target categories", "#36a495"),
            ("Missing predictor values", f"{int(data[predictors].isna().sum().sum()):,}", "Across predictor columns", "#9478d2"),
        ]
        for col, values in zip(st.columns(4), metrics):
            with col:
                kpi(*values)
        chart_col, profile_col = st.columns([1, 1.05], gap="large")
        with chart_col:
            distribution_panel(data[TARGET].value_counts())
        with profile_col:
            with st.container(border=True):
                panel_heading("Data profile", "Inspect types, completeness and distinct values.")
                profile = pd.DataFrame({
                    "Data type": data.dtypes.astype(str),
                    "Missing": data.isna().sum(),
                    "Unique": data.nunique(dropna=True),
                })
                st.dataframe(profile, use_container_width=True, height=235)
        with st.container(border=True):
            panel_heading("Dataset preview", f"Showing the first {min(15, len(data))} of {len(data):,} valid records.")
            st.dataframe(data.head(15), use_container_width=True, hide_index=True)
        st.button("Continue to model laboratory →", type="primary", on_click=go_to, args=("Train Models",))

elif page == "Train Models":
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        with st.container(border=True):
            panel_heading("Training configuration", "Uses a stratified train/test split. Models are ranked by test accuracy.")
            if st.session_state.data is not None:
                st.caption(f"Loaded: {st.session_state.data_name if 'data_name' in st.session_state else 'Dataset'} · {len(st.session_state.data):,} records")
                with st.expander("Change training dataset"):
                    upload = st.file_uploader("Upload training dataset", type=["csv"], key="train_upload")
                    accept_upload(upload)
            else:
                upload = st.file_uploader("Upload training dataset", type=["csv"], key="train_upload")
                accept_upload(upload)
            if st.session_state.data is not None:
                if st.button("Train and compare models", type="primary", use_container_width=True):
                    with st.spinner("Training and evaluating the classification models..."):
                        try:
                            results, summary, best_name, X, y = train_all(st.session_state.data)
                            st.session_state.results = results
                            st.session_state.summary = summary
                            st.session_state.best_name = best_name
                            st.session_state.features = list(X.columns)
                            st.session_state.trained = True
                            st.session_state.pop("last_prediction", None)
                        except Exception as exc:
                            st.error(f"Training failed: {exc}")
            else:
                st.info("Upload a labelled CSV to start training.")
    with right:
        cat_available = importlib.util.find_spec("catboost") is not None
        with st.container(border=True):
            panel_heading("Candidate models", "Model availability in this Python environment")
            html('''<div class="model-row"><div class="model-name">Random Forest</div><div class="panel-note">Ensemble of randomized decision trees</div></div>
            <div class="model-row"><div class="model-name">Gradient Boosting</div><div class="panel-note">Sequential boosted decision trees</div></div>''')
            st.markdown("**CatBoost**")
            st.caption("Available for training" if cat_available else "Optional · not installed; other models can train normally.")

    if not st.session_state.trained:
        with st.container(border=True):
            panel_heading("Evaluation results")
            empty_panel("No model trained", "Train the available models to see model rankings, held-out accuracy and diagnostic charts.")
    else:
        summary = st.session_state.summary
        best_name = st.session_state.best_name
        best = st.session_state.results[best_name]
        auc = "N/A" if np.isnan(best["auc"]) else f"{best['auc']:.3f}"
        metrics = [
            ("Highest-accuracy model", best_name, f"{len(summary)} models evaluated", "#426ee8"),
            ("Test accuracy", f"{best['accuracy']:.1%}", "Held-out test records", "#36a495"),
            ("Macro ROC-AUC", auc, "One-vs-rest, where available", "#9478d2"),
            ("Test samples", f"{len(best['y_test']):,}", f"{len(best['features'])} fitted predictors", "#7890ba"),
        ]
        for col, values in zip(st.columns(4), metrics):
            with col:
                kpi(*values)
        l, r = st.columns([1.12, 1], gap="large")
        with l:
            model_comparison_panel(summary, best_name)
        with r:
            with st.container(border=True):
                panel_heading("Confusion matrix", f"{best_name} · hold-out predictions")
                fig = confusion_figure(best)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
        with st.container(border=True):
            panel_heading("Performance details")
            comparison_tab, report_tab = st.tabs(["Model comparison", "Classification report"])
            with comparison_tab:
                display_summary = summary.copy()
                for col in ["Accuracy", "Macro ROC-AUC (OvR)"]:
                    display_summary[col] = display_summary[col].map(lambda x: "N/A" if pd.isna(x) else f"{x:.3f}")
                st.dataframe(display_summary, use_container_width=True, hide_index=True)
            with report_tab:
                report = classification_report(best["y_test"], best["pred"], labels=ENGAGEMENT_ORDER,
                                               output_dict=True, zero_division=0)
                st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)
        with st.container(border=True):
            panel_heading("Export and predict")
            d1, d2, d3 = st.columns(3)
            d1.download_button("Download comparison CSV", summary.to_csv(index=False).encode("utf-8"),
                               "model_comparison.csv", "text/csv", use_container_width=True)
            model_bytes = pickle.dumps({
                "pipeline": best["pipeline"], "features": best["features"],
                "target": TARGET, "classes": best["classes"],
            })
            d2.download_button("Download trained model", model_bytes, "player_engagement_model.pkl",
                               "application/octet-stream", use_container_width=True)
            d3.button("Predict a player →", type="primary", use_container_width=True,
                      on_click=go_to, args=("Predict a Player",))

elif page == "Predict a Player":
    if not st.session_state.trained:
        with st.container(border=True):
            panel_heading("Model required")
            empty_panel("Train a model first", "Upload a labelled dataset and train the classification models before making predictions.")
            st.button("Open model laboratory →", type="primary", on_click=go_to, args=("Train Models",))
    else:
        best_name = st.session_state.best_name
        best = st.session_state.results[best_name]
        reference = best["X_reference"]
        features = best["features"]
        st.caption(f"Active model: {best_name} · test accuracy {best['accuracy']:.1%}")
        values = {}
        l, r = st.columns([1.45, 1], gap="large")
        with l:
            with st.form("single_prediction"):
                panel_heading("Player profile", "Complete the predictor values using the ranges and categories observed during training.")
                for group, fields in feature_groups(features):
                    html(f'<div class="form-section"><span class="form-section-dot"></span>{escape(group)}</div>')
                    cols = st.columns(2)
                    for i, feature in enumerate(fields):
                        with cols[i % 2]:
                            values[feature] = show_input(feature, reference[feature],
                                                         f"player_{st.session_state.get('data_key','data')[:12]}_{feature}")
                submitted = st.form_submit_button("Predict engagement", type="primary", use_container_width=True)
        with r:
            if submitted:
                try:
                    row = pd.DataFrame([values], columns=features)
                    prediction = np.asarray(best["pipeline"].predict(row)).reshape(-1)[0]
                    probabilities = best["pipeline"].predict_proba(row)[0]
                    if len(probabilities) != len(best["classes"]) or not np.all(np.isfinite(probabilities)):
                        raise ValueError("The model did not return valid class probabilities.")
                    st.session_state.last_prediction = (
                        str(prediction), [(str(cls), float(p)) for cls, p in zip(best["classes"], probabilities)]
                    )
                except Exception as exc:
                    st.session_state.pop("last_prediction", None)
                    st.error(f"Prediction could not be completed: {exc}")
            prediction_result = st.session_state.get("last_prediction")
            if prediction_result:
                render_result(*prediction_result)
            else:
                render_result()

elif page == "Bulk Prediction":
    if not st.session_state.trained:
        with st.container(border=True):
            panel_heading("Model required")
            empty_panel("Train a model first", "The batch prediction workflow needs a trained classifier.")
            st.button("Open model laboratory →", type="primary", on_click=go_to, args=("Train Models",))
    else:
        best = st.session_state.results[st.session_state.best_name]
        features = best["features"]
        left, right = st.columns([1.45, 1], gap="large")
        with left:
            with st.container(border=True):
                panel_heading("Batch upload", "Upload records with the same predictor columns used during training. The target is not required.")
                bulk = st.file_uploader("Select player records", type=["csv"], key="bulk_upload")
                st.caption(f"Active model: {st.session_state.best_name}")
        with right:
            with st.container(border=True):
                panel_heading("Required columns", f"{len(features)} fitted predictor columns")
                with st.expander("View required CSV headers"):
                    st.code(", ".join(features), language=None)
                template = pd.DataFrame(columns=features).to_csv(index=False)
                st.download_button("Download CSV template", template, "player_input_template.csv",
                                   "text/csv", use_container_width=True)
        if bulk is not None:
            try:
                incoming = pd.read_csv(bulk)
                incoming.columns = incoming.columns.str.strip()
                missing = [c for c in features if c not in incoming.columns]
                if missing:
                    st.error("Missing required columns: " + ", ".join(missing))
                elif incoming.empty:
                    st.warning("The uploaded CSV contains no records.")
                else:
                    X_new = incoming[features].copy()
                    preds = np.asarray(best["pipeline"].predict(X_new)).reshape(-1)
                    probas = best["pipeline"].predict_proba(X_new)
                    output = incoming.copy()
                    output["PredictedEngagementLevel"] = preds
                    for i, cls in enumerate(best["classes"]):
                        output[f"Probability_{cls}"] = probas[:, i]
                    counts = output["PredictedEngagementLevel"].value_counts()
                    for col, item in zip(st.columns(4), [
                        ("Records processed", f"{len(output):,}", "Predictions generated", "#426ee8"),
                        ("Low", f"{counts.get('Low', 0):,}", "Predicted engagement", "#36a495"),
                        ("Medium", f"{counts.get('Medium', 0):,}", "Predicted engagement", "#5d7dea"),
                        ("High", f"{counts.get('High', 0):,}", "Predicted engagement", "#9478d2"),
                    ]):
                        with col:
                            kpi(*item)
                    distribution_panel(counts, "Predicted engagement distribution")
                    with st.container(border=True):
                        panel_heading("Prediction preview", f"Showing the first {min(len(output), 20)} records. Download the full results below.")
                        st.dataframe(output.head(20), use_container_width=True, hide_index=True)
                        st.download_button("Download all predictions", output.to_csv(index=False).encode("utf-8"),
                                           "player_engagement_predictions.csv", "text/csv", use_container_width=True)
            except Exception as exc:
                st.error(f"Could not process this file: {exc}")
        else:
            with st.container(border=True):
                panel_heading("Prediction output")
                empty_panel("Waiting for player records", "Upload a CSV to view the class distribution and download predicted engagement levels.")

with header_slot.container():
    render_header(page)
with side_slot.container():
    sidebar_status()

html('<div class="muted-footer">Academic prototype · Predictions depend on the training data and are estimates, not guarantees of individual player behaviour.</div>')
