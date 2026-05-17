"""
AIRBOT — Assistant de prevision qualite de l'air
Theme : Noir & Bleu | Sans icones | Interface professionnelle
"""

import streamlit as st
import pandas as pd
import pickle
import numpy as np
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
import os

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="AirBot — Qualite de l'Air",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CSS
# ============================================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

    /* === VARIABLES COULEURS : Bleu #3b82f6 | Cyan #06b6d4 === */

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp { background-color: #060b18; color: #e2e8f0; }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #061018 0%, #060b18 100%);
        border-right: 1px solid #0e4d5c;
    }
    [data-testid="stSidebar"] * { color: #cbd5e1 !important; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #06b6d4 !important; }

    .header-container {
        background: linear-gradient(135deg, #060b18 0%, #0a1e2e 40%, #0f1e45 70%, #060b18 100%);
        border: 1px solid #0e4d5c;
        border-top: 2px solid #06b6d4;
        border-radius: 12px;
        padding: 28px 36px;
        margin-bottom: 20px;
        text-align: center;
    }
    .header-title {
        font-size: 3em;
        font-weight: 800;
        background: linear-gradient(90deg, #3b82f6, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: 6px;
        text-transform: uppercase;
        margin: 0;
    }
    .header-sub {
        color: #0e7490;
        font-size: 0.95em;
        letter-spacing: 2px;
        margin-top: 6px;
        font-weight: 300;
    }

    .metric-card {
        background: linear-gradient(135deg, #060b18, #0a1e2e);
        border: 1px solid #0e4d5c;
        border-radius: 10px;
        padding: 18px 20px;
        text-align: center;
    }
    .metric-label {
        font-size: 0.75em;
        color: #0e7490;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        font-weight: 600;
    }
    .metric-value {
        font-size: 2em;
        font-weight: 800;
        color: #06b6d4;
        margin: 4px 0;
    }
    .metric-status {
        font-size: 0.85em;
        color: #64748b;
        font-weight: 400;
    }

    .chat-container {
        background: #060b18;
        border: 1px solid #0e4d5c;
        border-radius: 12px;
        padding: 20px;
        min-height: 400px;
        max-height: 600px;
        overflow-y: auto;
        margin-bottom: 16px;
    }

    [data-testid="stChatMessage"][data-testid*="user"] {
        background: #0a1e2e !important;
        border: 1px solid #0e4d5c !important;
        border-left: 3px solid #3b82f6 !important;
        border-radius: 10px !important;
        margin-bottom: 10px !important;
    }
    [data-testid="stChatMessage"] {
        background: #060f1c !important;
        border: 1px solid #0e4d5c !important;
        border-left: 3px solid #06b6d4 !important;
        border-radius: 10px !important;
        margin-bottom: 10px !important;
        padding: 12px 16px !important;
    }

    [data-testid="stChatInput"] {
        background: #060b18 !important;
        border: 1px solid #0e4d5c !important;
        border-radius: 10px !important;
    }
    [data-testid="stChatInput"] textarea {
        background: #060b18 !important;
        color: #e2e8f0 !important;
        border: none !important;
    }

    .stButton > button {
        background: #060f1c !important;
        color: #67e8f9 !important;
        border: 1px solid #0e4d5c !important;
        border-radius: 8px !important;
        font-size: 0.85em !important;
        font-weight: 600 !important;
        letter-spacing: 0.5px !important;
        padding: 8px 14px !important;
        transition: all 0.2s !important;
        width: 100% !important;
    }
    .stButton > button:hover {
        background: #0a1e2e !important;
        border-color: #06b6d4 !important;
        color: #ffffff !important;
        box-shadow: 0 0 8px rgba(6,182,212,0.3) !important;
    }

    .stSelectbox > div > div {
        background: #060b18 !important;
        color: #e2e8f0 !important;
        border: 1px solid #0e4d5c !important;
        border-radius: 8px !important;
    }

    [data-testid="stMetric"] {
        background: #060f1c;
        border: 1px solid #0e4d5c;
        border-radius: 8px;
        padding: 12px;
    }
    [data-testid="stMetricValue"] { color: #06b6d4 !important; }
    [data-testid="stMetricLabel"] { color: #0e7490 !important; }

    .stTabs [data-baseweb="tab-list"] {
        background: #060b18 !important;
        border-bottom: none !important;
        gap: 16px !important;
        padding-bottom: 4px !important;
    }
    .stTabs [data-baseweb="tab"] {
        background: #060f1c !important;
        color: #0e7490 !important;
        border: 1px solid #0e4d5c !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 0.82em !important;
        letter-spacing: 1.5px !important;
        padding: 8px 24px !important;
    }
    .stTabs [aria-selected="true"] {
        background: #0a1e2e !important;
        color: #06b6d4 !important;
        border: 1px solid #06b6d4 !important;
        border-radius: 8px !important;
    }

    .stProgress > div > div {
        background: linear-gradient(90deg, #3b82f6, #06b6d4) !important;
    }
    .stProgress > div { background: #060f1c !important; }

    .stAlert {
        background: #060f1c !important;
        border: 1px solid #0e4d5c !important;
        color: #e2e8f0 !important;
        border-radius: 8px !important;
    }

    .streamlit-expanderHeader {
        background: #060f1c !important;
        color: #06b6d4 !important;
        border: 1px solid #0e4d5c !important;
        border-radius: 8px !important;
    }

    .section-title {
        font-size: 0.8em;
        font-weight: 700;
        color: #06b6d4;
        letter-spacing: 2.5px;
        text-transform: uppercase;
        border-left: 3px solid #06b6d4;
        padding-left: 10px;
        margin: 16px 0 10px 0;
    }

    hr { border-color: #0e4d5c !important; }
    h1, h2, h3 { color: #3b82f6 !important; }
    h3 { color: #06b6d4 !important; }
    p, span, div { color: #e2e8f0; }

    .stCaption { color: #0e4d5c !important; font-size: 0.75em !important; }

    .footer {
        text-align: center;
        color: #0e4d5c;
        font-size: 0.75em;
        letter-spacing: 1px;
        padding: 16px 0 4px 0;
        border-top: 1px solid #060f1c;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CONFIG METIER
# ============================================================================

CITIES = {
    'Bruxelles': {'color': '#3b82f6', 'key': 'bruxelles'},
    'Anvers':    {'color': '#60a5fa', 'key': 'anvers'},
    'Liège':     {'color': '#93c5fd', 'key': 'liege'},
}

HORIZONS = [1, 6, 24]

THRESHOLDS = [
    ('Excellent',    0,  10,  '#22c55e'),
    ('Bon',         10,  25,  '#3b82f6'),
    ('Moyen',       25,  50,  '#f59e0b'),
    ('Mauvais',     50,  75,  '#ef4444'),
    ('Tres mauvais',75, 999,  '#7c3aed'),
]

CHART_LAYOUT = dict(
    paper_bgcolor="#060b18",
    plot_bgcolor="#060b18",
    font=dict(color="#e2e8f0", family="Inter"),
    xaxis=dict(gridcolor="#0e2a33", zerolinecolor="#0e2a33", tickfont=dict(color="#64748b")),
    yaxis=dict(gridcolor="#0e2a33", zerolinecolor="#0e2a33", tickfont=dict(color="#64748b")),
    margin=dict(l=50, r=30, t=55, b=40)
)

# Couleurs primaires : bleu #3b82f6 | cyan #06b6d4

# compteur global pour les clés uniques de graphiques
if 'chart_counter' not in st.session_state:
    st.session_state.chart_counter = 0

def next_chart_key(name):
    st.session_state.chart_counter += 1
    return f"{name}_{st.session_state.chart_counter}"

# ============================================================================
# CHARGEMENT
# ============================================================================

@st.cache_resource
def load_models():
    models = {}
    for city_name, info in CITIES.items():
        ck = info['key']
        for h in HORIZONS:
            for path in [
                f'models/xgboost_{ck}_pm2.5_h{h}.pkl',
                f'models/xgboost_{ck.replace("è","e")}_pm25_{h}h.pkl',
            ]:
                if os.path.exists(path):
                    with open(path, 'rb') as f:
                        models[(ck, h)] = pickle.load(f)
                    break
    return models

@st.cache_data
def load_city_data(city_key):
    for path in [
        f'data/features/{city_key}_features_2019-2026.csv',
        f'data/processed/{city_key}_complete_2019-2026.csv',
        f'data/features/{city_key}_features_2019-2024.csv',
        f'data/processed/{city_key}_complete_2019-2024.csv',
    ]:
        if os.path.exists(path):
            df = pd.read_csv(path, parse_dates=['timestamp'])
            return df.sort_values('timestamp').reset_index(drop=True)
    return None

# ============================================================================
# UTILITAIRES
# ============================================================================

def get_quality(pm25):
    for label, lo, hi, color in THRESHOLDS:
        if lo <= pm25 < hi:
            return label, color
    return 'Tres mauvais', '#7c3aed'

def get_reco(pm25):
    if pm25 <= 10:
        return "Qualite excellente — toutes les activites exterieures recommandees."
    elif pm25 <= 25:
        return "Bonne qualite — activites normales sans restriction."
    elif pm25 <= 50:
        return "Qualite moderee — limitez les efforts physiques intenses en exterieur."
    elif pm25 <= 75:
        return "Mauvaise qualite — evitez les activites physiques a l'exterieur."
    return "Tres mauvaise qualite — restez a l'interieur, aeration minimale."

# ============================================================================
# FEATURES & PREDICTIONS
# ============================================================================

def build_features(df, now):
    h, dow, month = now.hour, now.weekday(), now.month
    doy = now.timetuple().tm_yday
    is_weekend = int(dow >= 5)
    is_rush    = int(h in [7, 8, 9, 17, 18, 19])
    season     = (month % 12) // 3
    is_covid   = int(datetime(2020, 3, 15) <= now <= datetime(2021, 6, 30))

    def lag(arr, n):  return float(arr[-n]) if len(arr) >= n else float(arr[0])
    def rm(arr, w):   return float(np.mean(arr[-w:])) if len(arr) >= w else float(np.mean(arr))
    def rs(arr, w):   return float(np.std(arr[-w:]))  if len(arr) >= w else float(np.std(arr))

    r   = df.iloc[-1]
    p25 = df['PM2.5'].dropna().values
    p10 = df['PM10'].dropna().values
    no2 = df['NO2'].dropna().values
    o3  = df['O3'].dropna().values

    feats = {
        'temperature': float(r.get('temperature', 12)), 'humidity': float(r.get('humidity', 75)),
        'wind_speed': float(r.get('wind_speed', 15)), 'wind_direction': float(r.get('wind_direction', 180)),
        'pressure': float(r.get('pressure', 1013)), 'precipitation': float(r.get('precipitation', 0)),
        'year': now.year, 'month': month, 'day': now.day, 'hour': h,
        'day_of_week': dow, 'day_of_year': doy, 'is_weekend': is_weekend,
        'is_rush_hour': is_rush, 'season': season, 'is_covid_period': is_covid,
        **{f'PM2.5_lag_{n}': lag(p25, n) for n in [1,3,6,12,24]},
        **{f'PM10_lag_{n}':  lag(p10, n) for n in [1,3,6,12,24]},
        **{f'NO2_lag_{n}':   lag(no2, n) for n in [1,3,6,12,24]},
        **{f'O3_lag_{n}':    lag(o3,  n) for n in [1,3,6,12,24]},
        **{f'PM2.5_rolling_mean_{w}': rm(p25, w) for w in [3,6,12,24]},
        **{f'PM2.5_rolling_std_{w}':  rs(p25, w) for w in [3,6,12,24]},
        **{f'PM10_rolling_mean_{w}':  rm(p10, w) for w in [3,6,12,24]},
        **{f'PM10_rolling_std_{w}':   rs(p10, w) for w in [3,6,12,24]},
        **{f'NO2_rolling_mean_{w}':   rm(no2, w) for w in [3,6,12,24]},
        **{f'NO2_rolling_std_{w}':    rs(no2, w) for w in [3,6,12,24]},
        **{f'O3_rolling_mean_{w}':    rm(o3,  w) for w in [3,6,12,24]},
        **{f'O3_rolling_std_{w}':     rs(o3,  w) for w in [3,6,12,24]},
        'hour_sin': np.sin(2*np.pi*h/24),    'hour_cos': np.cos(2*np.pi*h/24),
        'day_of_week_sin': np.sin(2*np.pi*dow/7),  'day_of_week_cos': np.cos(2*np.pi*dow/7),
        'month_sin': np.sin(2*np.pi*month/12),      'month_cos': np.cos(2*np.pi*month/12),
        'day_of_year_sin': np.sin(2*np.pi*doy/365), 'day_of_year_cos': np.cos(2*np.pi*doy/365),
        'temp_humidity': float(r.get('temperature',12))*float(r.get('humidity',75)),
        'wind_x': float(r.get('wind_speed',15))*np.cos(np.radians(float(r.get('wind_direction',180)))),
        'wind_y': float(r.get('wind_speed',15))*np.sin(np.radians(float(r.get('wind_direction',180)))),
        'temp_rush': float(r.get('temperature',12))*is_rush,
        'rain_weekend': float(r.get('precipitation',0))*is_weekend,
        'PM2.5_diff_1': lag(p25,1)-lag(p25,2) if len(p25)>=2 else 0.0,
        'PM2.5_pct_change_1': (lag(p25,1)-lag(p25,2))/(lag(p25,2)+1e-6) if len(p25)>=2 else 0.0,
        'PM10_diff_1': lag(p10,1)-lag(p10,2) if len(p10)>=2 else 0.0,
        'PM10_pct_change_1': (lag(p10,1)-lag(p10,2))/(lag(p10,2)+1e-6) if len(p10)>=2 else 0.0,
        'NO2_diff_1': lag(no2,1)-lag(no2,2) if len(no2)>=2 else 0.0,
        'NO2_pct_change_1': (lag(no2,1)-lag(no2,2))/(lag(no2,2)+1e-6) if len(no2)>=2 else 0.0,
        'O3_diff_1': lag(o3,1)-lag(o3,2) if len(o3)>=2 else 0.0,
        'O3_pct_change_1': (lag(o3,1)-lag(o3,2))/(lag(o3,2)+1e-6) if len(o3)>=2 else 0.0,
    }
    return pd.DataFrame([feats]), float(p25[-1])

def predict(city_key, models, df):
    now = datetime.now()
    fv, pm25_now = build_features(df, now)
    preds = {'now': round(pm25_now, 1)}
    for h in HORIZONS:
        m = models.get((city_key, h))
        if m:
            try:
                feat_cols = list(m.feature_names_in_)
                X = fv.reindex(columns=feat_cols, fill_value=0.0)
            except AttributeError:
                X = fv.reindex(columns=[c for c in fv.columns], fill_value=0.0)
            preds[h] = round(max(float(m.predict(X)[0]), 0.0), 1)
        else:
            preds[h] = round(pm25_now, 1)
    return preds

# ============================================================================
# GRAPHIQUES
# ============================================================================

def chart_gauge(pm25):
    _, color = get_quality(pm25)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pm25,
        number={'suffix': ' µg/m³', 'font': {'color': '#3b82f6', 'size': 36}},
        title={'text': "PM2.5 — Concentration actuelle", 'font': {'size': 14, 'color': '#64748b'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#4b6cb7', 'tickfont': {'color': '#64748b'}},
            'bar': {'color': color, 'thickness': 0.25},
            'bgcolor': '#0f1e45',
            'bordercolor': '#1d3461',
            'steps': [
                {'range': [0,  10], 'color': '#052e16'},
                {'range': [10, 25], 'color': '#0f1e45'},
                {'range': [25, 50], 'color': '#451a03'},
                {'range': [50, 75], 'color': '#450a0a'},
                {'range': [75,100], 'color': '#2e1065'},
            ],
            'threshold': {'line': {'color': '#ef4444', 'width': 2}, 'thickness': 0.75, 'value': 25}
        }
    ))
    fig.update_layout(height=260, paper_bgcolor="#0a1128",
                      font=dict(color="#e2e8f0", family="Inter"),
                      margin=dict(l=30, r=30, t=60, b=20))
    return fig

def chart_forecast(preds, city):
    labels = ['Maintenant', 'H+1h', 'H+6h', 'H+24h']
    values = [preds['now'], preds[1], preds[6], preds[24]]
    colors = [get_quality(v)[1] for v in values]

    fig = go.Figure()
    # Zone remplie
    fig.add_trace(go.Scatter(
        x=labels, y=values, mode='lines+markers+text',
        line=dict(color='#06b6d4', width=2.5, shape='spline'),
        marker=dict(size=12, color=colors, line=dict(color='#060b18', width=2)),
        fill='tozeroy', fillcolor='rgba(6,182,212,0.07)',
        text=[f"{v:.1f}" for v in values], textposition='top center',
        textfont=dict(color='#93c5fd', size=12),
        hovertemplate='<b>%{x}</b><br>PM2.5 : %{y:.1f} µg/m³<extra></extra>'
    ))
    fig.add_hline(y=25, line_dash='dot', line_color='#ef4444', line_width=1.5,
                  annotation_text='Seuil OMS 25 µg/m³',
                  annotation_font_color='#ef4444', annotation_font_size=11)
    fig.update_layout(
        title=dict(text=f"Previsions multi-horizons — {city}", font=dict(color='#3b82f6', size=14)),
        xaxis_title=None, yaxis_title="PM2.5 (µg/m³)",
        height=340, hovermode='x unified', showlegend=False, **CHART_LAYOUT
    )
    return fig

def chart_comparison(models, all_data):
    city_preds = {}
    for city, info in CITIES.items():
        df = all_data.get(info['key'])
        if df is not None:
            p = predict(info['key'], models, df)
            city_preds[city] = {h: p.get(h, p['now']) for h in [1, 6, 24]}

    fig = go.Figure()
    horizon_colors = {'H+1h': '#3b82f6', 'H+6h': '#60a5fa', 'H+24h': '#93c5fd'}
    for h, hcolor in zip([1, 6, 24], ['#3b82f6', '#06b6d4', '#67e8f9']):
        fig.add_trace(go.Bar(
            name=f'H+{h}h',
            x=list(city_preds.keys()),
            y=[city_preds[c][h] for c in city_preds],
            marker_color=hcolor,
            marker_line_color='#060b18',
            marker_line_width=1.5,
            text=[f"{city_preds[c][h]:.1f}" for c in city_preds],
            textposition='outside',
            textfont=dict(color='#e2e8f0', size=11),
            hovertemplate='%{x} — H+'+str(h)+'h<br>PM2.5 : <b>%{y:.1f} µg/m³</b><extra></extra>'
        ))
    fig.add_hline(y=25, line_dash='dot', line_color='#ef4444', line_width=1.5,
                  annotation_text='Seuil OMS', annotation_font_color='#ef4444')
    fig.update_layout(
        title=dict(text="Comparaison des previsions — 3 villes", font=dict(color='#3b82f6', size=14)),
        barmode='group', yaxis_title="PM2.5 (µg/m³)",
        height=360, legend=dict(bgcolor='#0a1128', bordercolor='#1d3461'),
        **CHART_LAYOUT
    )
    return fig, city_preds

def chart_history(df, city):
    if df is None or len(df) < 48:
        return None
    last = df.tail(168).copy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=last['timestamp'], y=last['PM2.5'],
        mode='lines', line=dict(color='#06b6d4', width=1.8),
        fill='tozeroy', fillcolor='rgba(6,182,212,0.07)',
        name='PM2.5',
        hovertemplate='%{x|%d/%m %H:%M}<br>PM2.5 : <b>%{y:.1f} µg/m³</b><extra></extra>'
    ))
    fig.add_hline(y=25, line_dash='dot', line_color='#ef4444', line_width=1.5,
                  annotation_text='Seuil OMS', annotation_font_color='#ef4444')
    fig.update_layout(
        title=dict(text=f"Historique PM2.5 — {city} (7 derniers jours)", font=dict(color='#3b82f6', size=14)),
        xaxis_title=None, yaxis_title="PM2.5 (µg/m³)",
        height=320, showlegend=False, **CHART_LAYOUT
    )
    return fig

# ============================================================================
# CHATBOT
# ============================================================================

def chatbot_response(user_input, city, models, all_data):
    txt      = user_input.lower().strip()
    city_key = CITIES[city]['key']
    df       = all_data.get(city_key)

    kw_compare    = ['compar', 'toutes', 'villes', 'difference', 'trois', '3 vill']
    kw_current    = ['actuel', 'maintenant', "aujourd", 'qualite', 'air', 'niveau']
    kw_forecast   = ['prevision', 'prevoir', 'demain', 'futur', 'prochain', 'heure', 'h+']
    kw_reco       = ['recommand', 'conseil', 'sante', 'sport', 'sortir', 'exterieur', 'courir']
    kw_pm25       = ['pm2', 'pm25', 'particule', 'quoi', 'explication', 'definition', 'c\'est quoi']
    kw_help       = ['aide', 'help', 'bonjour', 'salut', 'hello', 'question', 'menu']
    kw_history    = ['histori', 'evolution', 'semaine', 'passe', 'graphique', 'courbe']

    if any(w in txt for w in kw_compare):
        chart, city_vals = chart_comparison(models, all_data)
        lines = []
        for c, hvals in city_vals.items():
            st_h1, _ = get_quality(hvals[1])
            lines.append(f"**{c}** — H+1h : {hvals[1]:.1f} µg/m³ ({st_h1}) | H+6h : {hvals[6]:.1f} | H+24h : {hvals[24]:.1f}")
        return {'type': 'comparison', 'chart': chart,
                'text': "### Comparaison des previsions — Bruxelles, Anvers, Liège\n\n" + "\n\n".join(lines)}

    if any(w in txt for w in kw_history):
        fig = chart_history(df, city)
        if fig:
            return {'type': 'history', 'chart': fig,
                    'text': f"### Historique PM2.5 — {city} (7 derniers jours)"}
        return {'type': 'info', 'text': "Donnees historiques insuffisantes."}

    if any(w in txt for w in kw_current):
        preds  = predict(city_key, models, df) if df is not None else {'now': 15.0}
        pm25   = preds['now']
        status, _ = get_quality(pm25)
        return {'type': 'current', 'pm25': pm25, 'status': status,
                'chart': chart_gauge(pm25), 'reco': get_reco(pm25)}

    if any(w in txt for w in kw_forecast):
        preds = predict(city_key, models, df) if df is not None else {'now':15,'1':15,'6':15,'24':15}
        return {'type': 'prediction', 'predictions': preds,
                'chart': chart_forecast(preds, city)}

    if any(w in txt for w in kw_reco):
        preds = predict(city_key, models, df) if df is not None else {'now': 15.0}
        pm25  = preds['now']
        status, _ = get_quality(pm25)
        sensibles = "Aucune precaution particuliere." if pm25 <= 25 \
                    else "Limitez le temps passe a l'exterieur — consultez un medecin si symptomes."
        return {'type': 'info', 'text': f"""### Recommandations — {city}

**Qualite actuelle : {status} ({pm25:.1f} µg/m³)**

{get_reco(pm25)}

---
**Groupes sensibles** (asthmatiques, personnes agees, enfants) :
{sensibles}
"""}

    if any(w in txt for w in kw_pm25):
        return {'type': 'info', 'text': """### PM2.5 — Particules fines

Les **PM2.5** sont des particules d'un diametre inferieur a 2,5 µm (30x plus petit qu'un cheveu).

**Sources principales**
- Trafic routier (~40 %)
- Chauffage bois et fioul (~30 %)
- Industrie (~20 %)
- Agriculture (~10 %)

**Effets sur la sante**
- Penetration profonde dans les poumons
- Atteinte de la circulation sanguine
- Risques cardiovasculaires et respiratoires

**Seuils OMS (2021)**

| Niveau | PM2.5 |
|--------|-------|
| Excellent | < 10 µg/m³ |
| Bon | 10 – 25 µg/m³ |
| Moyen | 25 – 50 µg/m³ |
| Mauvais | 50 – 75 µg/m³ |
| Tres mauvais | > 75 µg/m³ |
"""}

    if any(w in txt for w in kw_help):
        return {'type': 'info', 'text': f"""### AirBot — {city}

Prevision de la qualite de l'air en Belgique via **XGBoost** — entraine sur 6 ans de donnees (2019-2024).

**Questions disponibles**

| Question | Exemple |
|----------|---------|
| Qualite actuelle | *Quelle est la qualite de l'air ?* |
| Previsions | *Previsions pour les prochaines heures* |
| Recommandations | *Puis-je faire du sport ?* |
| Comparaison | *Compare les 3 villes* |
| Historique | *Montre l'evolution cette semaine* |
| Infos PM2.5 | *C'est quoi le PM2.5 ?* |
"""}

    return {'type': 'info',
            'text': "Je n'ai pas compris. Tapez **aide** pour voir les questions disponibles."}

# ============================================================================
# AFFICHAGE REPONSE
# ============================================================================

def show_response(response, key_prefix="r"):
    t = response['type']

    if t == 'current':
        status, color = get_quality(response['pm25'])
        col1, col2 = st.columns([1, 2])
        with col1:
            st.plotly_chart(response['chart'], use_container_width=True,
                            key=next_chart_key(f"{key_prefix}_gauge"))
        with col2:
            st.markdown(f"**Ville selectionnee** : {st.session_state.city}")
            st.markdown(f"**Concentration PM2.5** : `{response['pm25']:.1f} µg/m³`")
            st.markdown(f"**Niveau** : `{status}`")
            st.markdown("---")
            st.info(response['reco'])

    elif t == 'prediction':
        st.plotly_chart(response['chart'], use_container_width=True,
                        key=next_chart_key(f"{key_prefix}_forecast"))
        preds = response['predictions']
        cols  = st.columns(4)
        for col, (lbl, k) in zip(cols, [('Maintenant','now'),('+1h',1),('+6h',6),('+24h',24)]):
            v = preds[k]
            s, _ = get_quality(v)
            col.metric(lbl, f"{v:.1f} µg/m³", delta=s)

    elif t == 'comparison':
        st.markdown(response['text'])
        st.plotly_chart(response['chart'], use_container_width=True,
                        key=next_chart_key(f"{key_prefix}_cmp"))

    elif t == 'history':
        st.markdown(response['text'])
        st.plotly_chart(response['chart'], use_container_width=True,
                        key=next_chart_key(f"{key_prefix}_hist"))

    else:
        st.markdown(response['text'])

# ============================================================================
# MAIN
# ============================================================================

def main():
    models   = load_models()
    all_data = {info['key']: load_city_data(info['key']) for _, info in CITIES.items()}

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown('<div class="section-title">Ville</div>', unsafe_allow_html=True)
        city = st.selectbox("Ville", list(CITIES.keys()), label_visibility="collapsed")

        if 'city' not in st.session_state or st.session_state.city != city:
            st.session_state.city  = city
            st.session_state.messages = []
            st.rerun()

        city_key = CITIES[city]['key']
        df       = all_data.get(city_key)

        if df is not None:
            preds         = predict(city_key, models, df)
            pm25          = preds['now']
            status, color = get_quality(pm25)

            st.markdown('<div class="section-title">Statut actuel</div>', unsafe_allow_html=True)
            st.markdown(f"**{pm25:.1f} µg/m³**")
            st.markdown(f"`{status}`")
            pct = min(int(pm25), 100)
            st.progress(pct / 100)

            st.markdown('<div class="section-title">Prochaines heures</div>', unsafe_allow_html=True)
            for h in HORIZONS:
                v = preds.get(h, pm25)
                s, _ = get_quality(v)
                st.markdown(f"H+{h}h &nbsp; **{v:.1f} µg/m³** &nbsp; `{s}`")

        st.markdown("---")
        st.markdown('<div class="section-title">Navigation</div>', unsafe_allow_html=True)
        shortcuts = {
            "Qualite actuelle":  "section-qualite",
            "Previsions":        "section-previsions",
            "Recommandations":   "section-reco",
            "Historique":        "section-historique",
            "Assistant IA":      "section-chat",
        }
        for label, anchor in shortcuts.items():
            if st.button(label):
                st.session_state.scroll_to = anchor
                st.rerun()

        st.markdown("---")
        n_models = len(models)
        st.caption(f"{n_models} modele(s) XGBoost charge(s)")
        with st.expander("Seuils OMS — PM2.5"):
            for label, lo, hi, _ in THRESHOLDS:
                st.caption(f"{label} : {lo}–{hi if hi<999 else '+'} µg/m³")

    # ---- En-tete ----
    st.markdown("""
    <div class="header-container">
        <div class="header-title">AirBot</div>
        <div class="header-sub">Assistant de prevision de la qualite de l'air — Belgique</div>
    </div>
    """, unsafe_allow_html=True)

    # ---- Onglets ----
    tab_dashboard, tab_compare = st.tabs([
        "  TABLEAU DE BORD  ", "  COMPARAISON  "
    ])

    # ===== TAB DASHBOARD =====
    with tab_dashboard:

        # Injection JS scroll si bouton sidebar cliqué
        if 'scroll_to' in st.session_state:
            anchor = st.session_state.pop('scroll_to')
            import streamlit.components.v1 as components
            components.html(f"""
            <script>
            setTimeout(function() {{
                var el = window.parent.document.getElementById('{anchor}');
                if (el) el.scrollIntoView({{behavior: 'smooth', block: 'start'}});
            }}, 300);
            </script>
            """, height=0)

        if df is not None:
            preds         = predict(city_key, models, df)
            pm25          = preds['now']
            status, color = get_quality(pm25)

            st.markdown(f"### {city} — Tableau de bord PM2.5")

            # Metriques en ligne
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Maintenant",  f"{pm25:.1f} µg/m³",  status)
            c2.metric("H+1h",        f"{preds[1]:.1f} µg/m³",  get_quality(preds[1])[0])
            c3.metric("H+6h",        f"{preds[6]:.1f} µg/m³",  get_quality(preds[6])[0])
            c4.metric("H+24h",       f"{preds[24]:.1f} µg/m³", get_quality(preds[24])[0])

            st.markdown("---")

            # Section Qualite actuelle
            st.markdown('<div id="section-qualite"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Qualite actuelle</div>', unsafe_allow_html=True)
            col_g, col_f = st.columns([1, 2])
            with col_g:
                st.plotly_chart(chart_gauge(pm25), use_container_width=True,
                                key=next_chart_key("db_gauge"))
            with col_f:
                st.markdown(f"**Niveau : `{status}`**")
                st.markdown(f"**PM2.5 : {pm25:.1f} µg/m³**")

            st.markdown("---")

            # Section Recommandations
            st.markdown('<div id="section-reco"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Recommandations</div>', unsafe_allow_html=True)
            st.info(get_reco(pm25))

            st.markdown("---")

            # Section Previsions
            st.markdown('<div id="section-previsions"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Previsions multi-horizons</div>', unsafe_allow_html=True)
            st.plotly_chart(chart_forecast(preds, city), use_container_width=True,
                            key=next_chart_key("db_forecast"))

            st.markdown("---")

            # Section Historique
            st.markdown('<div id="section-historique"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Historique — 7 derniers jours</div>', unsafe_allow_html=True)
            fig_hist = chart_history(df, city)
            if fig_hist:
                st.plotly_chart(fig_hist, use_container_width=True,
                                key=next_chart_key("db_hist"))
        else:
            st.warning("Donnees non disponibles pour cette ville.")

        # ---- CHAT intégré dans le dashboard ----
        st.markdown("---")
        st.markdown('<div id="section-chat"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Assistant IA</div>', unsafe_allow_html=True)

        if 'messages' not in st.session_state:
            st.session_state.messages = []

        if not st.session_state.messages:
            st.session_state.messages.append({'role': 'assistant', 'content': {
                'type': 'info',
                'text': f"Bienvenue sur **AirBot** — {city}. Posez votre question sur la qualite de l'air."
            }})

        for i, msg in enumerate(st.session_state.messages):
            if msg['role'] == 'user':
                st.markdown(f"""
                <div style="background:#0a1e2e;border:1px solid #0e4d5c;border-left:3px solid #3b82f6;
                border-radius:8px;padding:10px 16px;margin:6px 0;text-align:right;color:#e2e8f0;">
                <span style="font-size:0.75em;color:#0e7490;letter-spacing:1px;text-transform:uppercase;">Vous</span><br>
                {msg['content']}
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown('<div style="background:#060f1c;border:1px solid #0e4d5c;border-left:3px solid #06b6d4;border-radius:8px;padding:10px 16px;margin:6px 0;"><span style="font-size:0.75em;color:#06b6d4;letter-spacing:1px;text-transform:uppercase;">AirBot</span></div>', unsafe_allow_html=True)
                show_response(msg['content'], key_prefix=f"m{i}")

        prompt = None
        if 'suggested_q' in st.session_state:
            prompt = st.session_state.pop('suggested_q')
        else:
            prompt = st.chat_input("Posez votre question sur la qualite de l'air...")

        if prompt:
            st.session_state.messages.append({'role': 'user', 'content': prompt})
            with st.spinner("Analyse..."):
                response = chatbot_response(prompt, city, models, all_data)
            st.session_state.messages.append({'role': 'assistant', 'content': response})
            st.rerun()

    # ===== TAB COMPARAISON =====
    with tab_compare:
        st.markdown("### Comparaison — Bruxelles, Anvers, Liège")
        fig_cmp, city_vals = chart_comparison(models, all_data)
        st.plotly_chart(fig_cmp, use_container_width=True,
                        key=next_chart_key("cmp_main"))

        st.markdown("---")
        cols = st.columns(3)
        for col, (cname, hvals) in zip(cols, city_vals.items()):
            with col:
                st.markdown(f"**{cname}**")
                for h in [1, 6, 24]:
                    v = hvals[h]
                    s, _ = get_quality(v)
                    col.metric(f"H+{h}h", f"{v:.1f} µg/m³", s)

    # ---- Footer ----
    st.markdown(
        '<div class="footer">Memoire Master — Prevision de la qualite de l\'air en Belgique'
        ' | XGBoost + LSTM + ARIMA | Bruxelles · Anvers · Liège | 2025</div>',
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()