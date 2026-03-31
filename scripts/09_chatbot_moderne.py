"""
CHATBOT DYNAMIQUE - QUALITE DE L'AIR
Description : Chatbot Streamlit utilisant les vrais modeles XGBoost entraines
              pour predire le PM2.5 a Bruxelles, Liège et Anvers
Theme : Noir et Bleu - sans icones
"""

import streamlit as st
import pandas as pd
import pickle
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
import os

# ============================================================================
# CONFIGURATION PAGE
# ============================================================================

st.set_page_config(
    page_title="AirBot - Qualite de l'Air",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CSS  NOIR & BLEU
# ============================================================================

st.markdown("""
<style>
    /* Fond general */
    .stApp {
        background-color: #0a0e1a;
        color: #e2e8f0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0f1629;
        border-right: 1px solid #1e3a8a;
    }
    [data-testid="stSidebar"] * {
        color: #cbd5e1 !important;
    }

    /* Titre principal */
    .main-title {
        font-size: 2.8em;
        font-weight: 800;
        color: #3b82f6;
        text-align: center;
        letter-spacing: 2px;
        margin-bottom: 4px;
        text-transform: uppercase;
    }
    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 1em;
        margin-bottom: 20px;
        letter-spacing: 1px;
    }

    /* Boutons */
    .stButton > button {
        background-color: #1e3a8a;
        color: #e2e8f0 !important;
        border: 1px solid #3b82f6;
        border-radius: 6px;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: background-color 0.2s;
    }
    .stButton > button:hover {
        background-color: #2563eb;
        border-color: #60a5fa;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background-color: #111827;
        border: 1px solid #1e3a8a;
        border-radius: 8px;
        margin-bottom: 8px;
    }

    /* Input chat */
    [data-testid="stChatInput"] textarea {
        background-color: #111827 !important;
        color: #e2e8f0 !important;
        border: 1px solid #1e3a8a !important;
        border-radius: 8px !important;
    }

    /* Selectbox */
    .stSelectbox > div > div {
        background-color: #111827 !important;
        color: #e2e8f0 !important;
        border: 1px solid #1e3a8a !important;
    }

    /* Metriques */
    [data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1e3a8a;
        border-radius: 8px;
        padding: 10px;
    }
    [data-testid="stMetricValue"] {
        color: #3b82f6 !important;
    }

    /* Info / warning boxes */
    .stAlert {
        background-color: #111827;
        border: 1px solid #1e3a8a;
        color: #e2e8f0;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background-color: #111827 !important;
        color: #3b82f6 !important;
        border: 1px solid #1e3a8a !important;
    }

    /* Separateur */
    hr {
        border-color: #1e3a8a !important;
    }

    /* Progress bar */
    .stProgress > div > div {
        background-color: #3b82f6 !important;
    }

    /* Texte general */
    p, span, label, div {
        color: #e2e8f0;
    }
    h1, h2, h3 {
        color: #3b82f6;
    }

    /* Caption */
    .stCaption {
        color: #475569 !important;
    }

    /* Spinner */
    .stSpinner > div {
        border-top-color: #3b82f6 !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CONFIGURATION
# ============================================================================

CITIES = {
    'Bruxelles': {'color': '#3b82f6', 'key': 'bruxelles'},
    'Liège':     {'color': '#60a5fa', 'key': 'liège'},
    'Anvers':    {'color': '#93c5fd', 'key': 'anvers'}
}

HORIZONS = [1, 6, 24]

THRESHOLDS = {
    'Excellent':    (0,  10,  '#22c55e'),
    'Bon':          (10, 25,  '#3b82f6'),
    'Moyen':        (25, 50,  '#f59e0b'),
    'Mauvais':      (50, 75,  '#ef4444'),
    'Tres mauvais': (75, 999, '#7c3aed'),
}

# ============================================================================
# CHARGEMENT DES DONNEES ET MODELES
# ============================================================================

@st.cache_resource
def load_models():
    models = {}
    for city_key in ['bruxelles', 'liège', 'anvers']:
        for h in HORIZONS:
            path = f'models/xgboost_{city_key}_pm2.5_h{h}.pkl'
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    models[(city_key, h)] = pickle.load(f)
    return models

@st.cache_data
def load_city_data(city_key):
    path_features  = f'data/features/{city_key}_features_2019-2024.csv'
    path_processed = f'data/processed/{city_key}_complete_2019-2024.csv'
    if os.path.exists(path_features):
        df = pd.read_csv(path_features, parse_dates=['timestamp'])
    elif os.path.exists(path_processed):
        df = pd.read_csv(path_processed, parse_dates=['timestamp'])
    else:
        return None
    return df.sort_values('timestamp').reset_index(drop=True)

# ============================================================================
# FEATURES
# ============================================================================

def build_feature_vector(df, now: datetime):
    last_rows = df.tail(24).copy()
    last_row  = last_rows.iloc[-1]

    pm25_now = float(last_row.get('PM2.5', 15.0))

    h   = now.hour
    dow = now.weekday()
    month = now.month
    doy   = now.timetuple().tm_yday
    is_weekend = int(dow >= 5)
    is_rush    = int(h in [7, 8, 9, 17, 18, 19])
    season     = (month % 12) // 3
    is_covid   = int(datetime(2020, 3, 15) <= now <= datetime(2021, 6, 30))

    pm25_vals = df['PM2.5'].dropna().values
    pm10_vals = df['PM10'].dropna().values
    no2_vals  = df['NO2'].dropna().values
    o3_vals   = df['O3'].dropna().values

    def lag(arr, n):
        return float(arr[-n]) if len(arr) >= n else float(arr[0])
    def rolling_mean(arr, w):
        return float(np.mean(arr[-w:])) if len(arr) >= w else float(np.mean(arr))
    def rolling_std(arr, w):
        return float(np.std(arr[-w:])) if len(arr) >= w else float(np.std(arr))

    features = {
        'temperature':    float(last_row.get('temperature', 12.0)),
        'humidity':       float(last_row.get('humidity', 75.0)),
        'wind_speed':     float(last_row.get('wind_speed', 15.0)),
        'wind_direction': float(last_row.get('wind_direction', 180.0)),
        'pressure':       float(last_row.get('pressure', 1013.0)),
        'precipitation':  float(last_row.get('precipitation', 0.0)),
        'year': now.year, 'month': month, 'day': now.day, 'hour': h,
        'day_of_week': dow, 'day_of_year': doy,
        'is_weekend': is_weekend, 'is_rush_hour': is_rush,
        'season': season, 'is_covid_period': is_covid,
        'PM2.5_lag_1':  lag(pm25_vals, 1),  'PM2.5_lag_3':  lag(pm25_vals, 3),
        'PM2.5_lag_6':  lag(pm25_vals, 6),  'PM2.5_lag_12': lag(pm25_vals, 12),
        'PM2.5_lag_24': lag(pm25_vals, 24),
        'PM10_lag_1':   lag(pm10_vals, 1),  'PM10_lag_3':   lag(pm10_vals, 3),
        'PM10_lag_6':   lag(pm10_vals, 6),  'PM10_lag_12':  lag(pm10_vals, 12),
        'PM10_lag_24':  lag(pm10_vals, 24),
        'NO2_lag_1':    lag(no2_vals, 1),   'NO2_lag_3':    lag(no2_vals, 3),
        'NO2_lag_6':    lag(no2_vals, 6),   'NO2_lag_12':   lag(no2_vals, 12),
        'NO2_lag_24':   lag(no2_vals, 24),
        'O3_lag_1':     lag(o3_vals, 1),    'O3_lag_3':     lag(o3_vals, 3),
        'O3_lag_6':     lag(o3_vals, 6),    'O3_lag_12':    lag(o3_vals, 12),
        'O3_lag_24':    lag(o3_vals, 24),
        'PM2.5_rolling_mean_3':  rolling_mean(pm25_vals, 3),
        'PM2.5_rolling_std_3':   rolling_std(pm25_vals, 3),
        'PM2.5_rolling_mean_6':  rolling_mean(pm25_vals, 6),
        'PM2.5_rolling_std_6':   rolling_std(pm25_vals, 6),
        'PM2.5_rolling_mean_12': rolling_mean(pm25_vals, 12),
        'PM2.5_rolling_std_12':  rolling_std(pm25_vals, 12),
        'PM2.5_rolling_mean_24': rolling_mean(pm25_vals, 24),
        'PM2.5_rolling_std_24':  rolling_std(pm25_vals, 24),
        'PM10_rolling_mean_3':   rolling_mean(pm10_vals, 3),
        'PM10_rolling_std_3':    rolling_std(pm10_vals, 3),
        'PM10_rolling_mean_6':   rolling_mean(pm10_vals, 6),
        'PM10_rolling_std_6':    rolling_std(pm10_vals, 6),
        'PM10_rolling_mean_12':  rolling_mean(pm10_vals, 12),
        'PM10_rolling_std_12':   rolling_std(pm10_vals, 12),
        'PM10_rolling_mean_24':  rolling_mean(pm10_vals, 24),
        'PM10_rolling_std_24':   rolling_std(pm10_vals, 24),
        'NO2_rolling_mean_3':    rolling_mean(no2_vals, 3),
        'NO2_rolling_std_3':     rolling_std(no2_vals, 3),
        'NO2_rolling_mean_6':    rolling_mean(no2_vals, 6),
        'NO2_rolling_std_6':     rolling_std(no2_vals, 6),
        'NO2_rolling_mean_12':   rolling_mean(no2_vals, 12),
        'NO2_rolling_std_12':    rolling_std(no2_vals, 12),
        'NO2_rolling_mean_24':   rolling_mean(no2_vals, 24),
        'NO2_rolling_std_24':    rolling_std(no2_vals, 24),
        'O3_rolling_mean_3':     rolling_mean(o3_vals, 3),
        'O3_rolling_std_3':      rolling_std(o3_vals, 3),
        'O3_rolling_mean_6':     rolling_mean(o3_vals, 6),
        'O3_rolling_std_6':      rolling_std(o3_vals, 6),
        'O3_rolling_mean_12':    rolling_mean(o3_vals, 12),
        'O3_rolling_std_12':     rolling_std(o3_vals, 12),
        'O3_rolling_mean_24':    rolling_mean(o3_vals, 24),
        'O3_rolling_std_24':     rolling_std(o3_vals, 24),
        'hour_sin':         np.sin(2 * np.pi * h / 24),
        'hour_cos':         np.cos(2 * np.pi * h / 24),
        'day_of_week_sin':  np.sin(2 * np.pi * dow / 7),
        'day_of_week_cos':  np.cos(2 * np.pi * dow / 7),
        'month_sin':        np.sin(2 * np.pi * month / 12),
        'month_cos':        np.cos(2 * np.pi * month / 12),
        'day_of_year_sin':  np.sin(2 * np.pi * doy / 365),
        'day_of_year_cos':  np.cos(2 * np.pi * doy / 365),
        'temp_humidity': float(last_row.get('temperature', 12.0)) * float(last_row.get('humidity', 75.0)),
        'wind_x': float(last_row.get('wind_speed', 15.0)) * np.cos(np.radians(float(last_row.get('wind_direction', 180.0)))),
        'wind_y': float(last_row.get('wind_speed', 15.0)) * np.sin(np.radians(float(last_row.get('wind_direction', 180.0)))),
        'temp_rush':    float(last_row.get('temperature', 12.0)) * is_rush,
        'rain_weekend': float(last_row.get('precipitation', 0.0)) * is_weekend,
        'PM2.5_diff_1':       lag(pm25_vals, 1) - lag(pm25_vals, 2) if len(pm25_vals) >= 2 else 0.0,
        'PM2.5_pct_change_1': (lag(pm25_vals, 1) - lag(pm25_vals, 2)) / (lag(pm25_vals, 2) + 1e-6) if len(pm25_vals) >= 2 else 0.0,
        'PM10_diff_1':        lag(pm10_vals, 1) - lag(pm10_vals, 2) if len(pm10_vals) >= 2 else 0.0,
        'PM10_pct_change_1':  (lag(pm10_vals, 1) - lag(pm10_vals, 2)) / (lag(pm10_vals, 2) + 1e-6) if len(pm10_vals) >= 2 else 0.0,
        'NO2_diff_1':         lag(no2_vals, 1) - lag(no2_vals, 2) if len(no2_vals) >= 2 else 0.0,
        'NO2_pct_change_1':   (lag(no2_vals, 1) - lag(no2_vals, 2)) / (lag(no2_vals, 2) + 1e-6) if len(no2_vals) >= 2 else 0.0,
        'O3_diff_1':          lag(o3_vals, 1) - lag(o3_vals, 2) if len(o3_vals) >= 2 else 0.0,
        'O3_pct_change_1':    (lag(o3_vals, 1) - lag(o3_vals, 2)) / (lag(o3_vals, 2) + 1e-6) if len(o3_vals) >= 2 else 0.0,
    }
    return pd.DataFrame([features]), pm25_now

# ============================================================================
# PREDICTIONS
# ============================================================================

def predict_all_horizons(city_key, models, df):
    now = datetime.now()
    feature_df, pm25_now = build_feature_vector(df, now)
    predictions = {'now': round(pm25_now, 1)}
    for h in HORIZONS:
        model = models.get((city_key, h))
        if model is not None:
            X = feature_df.reindex(columns=list(model.feature_names_in_), fill_value=0.0)
            predictions[h] = round(max(float(model.predict(X)[0]), 0.0), 1)
        else:
            predictions[h] = round(pm25_now, 1)
    return predictions

# ============================================================================
# UTILITAIRES
# ============================================================================

def get_quality_status(pm25):
    for label, (lo, hi, color) in THRESHOLDS.items():
        if lo <= pm25 < hi:
            return label, color
    return 'Tres mauvais', '#7c3aed'

def get_recommendations(pm25):
    if pm25 <= 10:
        return "Qualite excellente. Toutes les activites exterieures sont recommandees."
    elif pm25 <= 25:
        return "Bonne qualite de l'air. Activites normales sans restriction."
    elif pm25 <= 50:
        return "Qualite moderee. Limitez les efforts physiques intenses en exterieur."
    elif pm25 <= 75:
        return "Mauvaise qualite. Evitez les activites physiques a l'exterieur. Groupes sensibles : restez a l'interieur."
    else:
        return "Tres mauvaise qualite. Restez a l'interieur et aerez le moins possible."

# ============================================================================
# GRAPHIQUES  (theme noir & bleu)
# ============================================================================

CHART_LAYOUT = dict(
    paper_bgcolor="#111827",
    plot_bgcolor="#111827",
    font=dict(color="#e2e8f0"),
    xaxis=dict(gridcolor="#1e3a8a", zerolinecolor="#1e3a8a"),
    yaxis=dict(gridcolor="#1e3a8a", zerolinecolor="#1e3a8a"),
    margin=dict(l=40, r=20, t=50, b=40)
)

def create_gauge(pm25):
    _, color = get_quality_status(pm25)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pm25,
        title={'text': "PM2.5 (µg/m³)", 'font': {'size': 18, 'color': '#e2e8f0'}},
        number={'font': {'color': '#3b82f6', 'size': 40}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#e2e8f0'},
            'bar':  {'color': color},
            'bgcolor': '#1e3a8a',
            'steps': [
                {'range': [0,  10],  'color': '#052e16'},
                {'range': [10, 25],  'color': '#1e3a8a'},
                {'range': [25, 50],  'color': '#78350f'},
                {'range': [50, 75],  'color': '#7f1d1d'},
                {'range': [75, 100], 'color': '#3b0764'},
            ],
            'threshold': {'line': {'color': '#ef4444', 'width': 3}, 'value': 25}
        }
    ))
    fig.update_layout(height=260, paper_bgcolor="#111827",
                      font=dict(color="#e2e8f0"), margin=dict(l=20, r=20, t=50, b=10))
    return fig

def create_forecast_chart(predictions):
    labels = ['Maintenant', '+1h', '+6h', '+24h']
    values = [predictions['now'], predictions[1], predictions[6], predictions[24]]
    colors = [get_quality_status(v)[1] for v in values]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=labels, y=values,
        mode='lines+markers',
        line=dict(color='#3b82f6', width=3),
        marker=dict(size=14, color=colors, line=dict(color='#0a0e1a', width=2)),
        fill='tozeroy', fillcolor='rgba(59,130,246,0.12)',
        hovertemplate='%{x}<br>PM2.5 : <b>%{y:.1f} µg/m³</b><extra></extra>'
    ))
    fig.add_hline(y=25, line_dash='dash', line_color='#ef4444',
                  annotation_text='Seuil OMS (25)', annotation_position='top right',
                  annotation_font_color='#ef4444')
    fig.update_layout(
        title=dict(text="Previsions PM2.5 — modele XGBoost", font=dict(color='#3b82f6')),
        xaxis_title="Horizon", yaxis_title="PM2.5 (µg/m³)",
        height=360, hovermode='x unified', **CHART_LAYOUT
    )
    return fig

def create_cities_comparison(models, all_data):
    city_values = {}
    for city, info in CITIES.items():
        df = all_data.get(info['key'])
        if df is not None:
            preds = predict_all_horizons(info['key'], models, df)
            city_values[city] = preds[1]

    cities = list(city_values.keys())
    values = list(city_values.values())
    colors = [get_quality_status(v)[1] for v in values]

    fig = go.Figure(go.Bar(
        x=cities, y=values,
        marker=dict(color=colors, line=dict(color='#0a0e1a', width=2)),
        text=[f"{v:.1f} µg/m³" for v in values],
        textposition='outside',
        textfont=dict(color='#e2e8f0'),
        hovertemplate='%{x}<br>PM2.5 : <b>%{y:.1f} µg/m³</b><extra></extra>'
    ))
    fig.add_hline(y=25, line_dash='dash', line_color='#ef4444',
                  annotation_text='Seuil OMS', annotation_position='top right',
                  annotation_font_color='#ef4444')
    fig.update_layout(
        title=dict(text="Comparaison PM2.5 H+1 — 3 villes", font=dict(color='#3b82f6')),
        yaxis_title="PM2.5 (µg/m³)", height=360,
        showlegend=False, **CHART_LAYOUT
    )
    return fig, city_values

# ============================================================================
# LOGIQUE CHATBOT
# ============================================================================

def chatbot_response(user_input, city, models, all_data):
    txt      = user_input.lower()
    city_key = CITIES[city]['key']
    df       = all_data.get(city_key)

    # Comparaison villes
    if any(w in txt for w in ['compar', 'toutes', 'villes', 'difference', 'trois']):
        chart, city_vals = create_cities_comparison(models, all_data)
        lines = [f"**{c}** : {v:.1f} µg/m³ — {get_quality_status(v)[0]}"
                 for c, v in city_vals.items()]
        return {
            'type': 'comparison',
            'chart': chart,
            'text': "### Comparaison entre les villes (prevision H+1)\n\n" + "\n\n".join(lines)
        }

    # Qualite actuelle
    if any(w in txt for w in ['actuel', 'maintenant', "aujourd", 'qualite', 'air']):
        preds = predict_all_horizons(city_key, models, df) if df is not None else {'now': 15.0}
        pm25  = preds['now']
        status, _ = get_quality_status(pm25)
        return {
            'type': 'current',
            'pm25': pm25, 'status': status,
            'chart': create_gauge(pm25),
            'reco': get_recommendations(pm25)
        }

    # Previsions
    if any(w in txt for w in ['prevision', 'prevoir', 'demain', 'futur', 'prochain', 'heure']):
        if df is not None:
            preds = predict_all_horizons(city_key, models, df)
        else:
            preds = {'now': 15.0, 1: 15.0, 6: 15.0, 24: 15.0}
        return {
            'type': 'prediction',
            'predictions': preds,
            'chart': create_forecast_chart(preds)
        }

    # Recommandations
    if any(w in txt for w in ['recommandation', 'conseil', 'sante', 'sport', 'sortir', 'exterieur']):
        preds = predict_all_horizons(city_key, models, df) if df is not None else {'now': 15.0}
        pm25  = preds['now']
        status, _ = get_quality_status(pm25)
        reco_sensibles = "Aucune precaution particuliere." if pm25 <= 25 else "Limitez le temps passe a l'exterieur et consultez un medecin si symptomes."
        return {
            'type': 'info',
            'text': f"""### Recommandations — {city}

**Qualite actuelle : {status} ({pm25:.1f} µg/m³)**

{get_recommendations(pm25)}

---
**Groupes sensibles** (asthmatiques, personnes agees, enfants) :
{reco_sensibles}
"""
        }

    # Info PM2.5
    if any(w in txt for w in ['pm2', 'pm25', 'particule', 'quoi', 'explication', 'definition']):
        return {
            'type': 'info',
            'text': """### Qu'est-ce que le PM2.5 ?

Les **PM2.5** sont des particules fines d'un diametre inferieur a 2,5 µm — soit 30 fois plus petit qu'un cheveu humain.

**Sources principales**
- Trafic routier (~40 %)
- Chauffage au bois et fioul (~30 %)
- Industrie (~20 %)
- Agriculture et autres (~10 %)

**Effets sur la sante**
- Penetrent profondement dans les poumons
- Atteignent la circulation sanguine
- Risques cardiovasculaires et respiratoires a long terme

**Seuils OMS (2021)**

| Niveau | Valeur |
|--------|--------|
| Excellent | < 10 µg/m³ |
| Bon | 10 – 25 µg/m³ |
| Moyen | 25 – 50 µg/m³ |
| Mauvais | 50 – 75 µg/m³ |
| Tres mauvais | > 75 µg/m³ |
"""
        }

    # Aide / bonjour
    if any(w in txt for w in ['aide', 'help', 'bonjour', 'salut', 'hello', 'comment']):
        return {
            'type': 'info',
            'text': f"""### Bienvenue sur AirBot — {city}

Je previs la concentration de **PM2.5** a Bruxelles, Liège et Anvers grace a un modele **XGBoost** entraine sur 6 ans de donnees (2019 – 2024).

**Questions disponibles :**
- Quelle est la qualite de l'air maintenant ?
- Donne-moi les previsions pour les prochaines heures
- Est-ce que je peux faire du sport ?
- Compare les 3 villes
- C'est quoi le PM2.5 ?
"""
        }

    # Defaut
    return {
        'type': 'info',
        'text': "Je n'ai pas compris votre question. Tapez **aide** pour voir ce que je peux faire."
    }

# ============================================================================
# AFFICHAGE REPONSE
# ============================================================================

def display_response(response, key_prefix="resp"):
    t = response['type']

    if t == 'current':
        st.markdown(f"### Qualite actuelle a {st.session_state.city} : **{response['status']}**")
        st.markdown(f"**PM2.5 : {response['pm25']:.1f} µg/m³**")
        st.plotly_chart(response['chart'], use_container_width=True, key=f"{key_prefix}_gauge")
        st.info(response['reco'])

    elif t == 'prediction':
        st.markdown("### Previsions PM2.5 — modele XGBoost")
        st.plotly_chart(response['chart'], use_container_width=True, key=f"{key_prefix}_forecast")
        preds = response['predictions']
        cols  = st.columns(4)
        for col, (label, key) in zip(cols, [('Maintenant', 'now'), ('+1h', 1), ('+6h', 6), ('+24h', 24)]):
            v = preds[key]
            s, _ = get_quality_status(v)
            col.metric(label, f"{v:.1f} µg/m³", delta=s)

    elif t == 'comparison':
        st.markdown(response['text'])
        st.plotly_chart(response['chart'], use_container_width=True, key=f"{key_prefix}_comparison")

    else:
        st.markdown(response['text'])

# ============================================================================
# INTERFACE PRINCIPALE
# ============================================================================

def main():

    models   = load_models()
    all_data = {info['key']: load_city_data(info['key']) for _, info in CITIES.items()}

    # En-tete
    st.markdown('<h1 class="main-title">AirBot</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Assistant de prevision de la qualite de l\'air en Belgique — XGBoost</p>',
                unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### Ville")
        city = st.selectbox("Selectionnez une ville", list(CITIES.keys()))

        if 'city' not in st.session_state or st.session_state.city != city:
            st.session_state.city = city
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")

        # Statut live
        city_key = CITIES[city]['key']
        df = all_data.get(city_key)
        if df is not None:
            preds  = predict_all_horizons(city_key, models, df)
            pm25   = preds['now']
            status, color = get_quality_status(pm25)
            st.markdown("### Statut actuel")
            st.markdown(f"**{status}**")
            st.markdown(f"**{pm25:.1f} µg/m³**")
            st.progress(min(int(pm25), 100) / 100)

        st.markdown("---")

        with st.expander("Seuils OMS — PM2.5"):
            st.markdown("""
| Niveau | PM2.5 |
|--------|-------|
| Excellent | < 10 µg/m³ |
| Bon | 10 – 25 µg/m³ |
| Moyen | 25 – 50 µg/m³ |
| Mauvais | 50 – 75 µg/m³ |
| Tres mauvais | > 75 µg/m³ |
""")

        st.markdown("---")
        st.markdown("### Questions suggérées")
        suggestions = {
            "Qualite actuelle":    "Quelle est la qualite de l'air maintenant ?",
            "Previsions":          "Prevision pour les prochaines heures",
            "Recommandations":     "Est-ce que je peux faire du sport ?",
            "Comparer les villes": "Compare les 3 villes",
        }
        for label, question in suggestions.items():
            if st.button(label, use_container_width=True):
                st.session_state.suggested_q = question

        st.markdown("---")
        st.caption(f"{len(models)} modele(s) XGBoost charge(s)")

    # Zone de chat
    st.markdown("---")
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    if not st.session_state.messages:
        welcome = {
            'type': 'info',
            'text': f"""### Bienvenue sur AirBot — {city}

Je previs la concentration de **PM2.5** a Bruxelles, Liège et Anvers grace a un modele **XGBoost** entraine sur 6 ans de donnees (2019 – 2024).

Posez votre question ou utilisez les suggestions dans le menu gauche.
"""
        }
        st.session_state.messages.append({'role': 'assistant', 'content': welcome})

    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg['role']):
            if msg['role'] == 'assistant':
                display_response(msg['content'], key_prefix=f"msg_{i}")
            else:
                st.markdown(msg['content'])

    prompt = None
    if 'suggested_q' in st.session_state:
        prompt = st.session_state.pop('suggested_q')
    else:
        prompt = st.chat_input("Posez votre question...")

    if prompt:
        st.session_state.messages.append({'role': 'user', 'content': prompt})
        with st.chat_message('user'):
            st.markdown(prompt)

        with st.spinner("Analyse en cours..."):
            response = chatbot_response(prompt, city, models, all_data)

        st.session_state.messages.append({'role': 'assistant', 'content': response})
        with st.chat_message('assistant'):
            display_response(response, key_prefix="latest")

        st.rerun()

    st.markdown("---")
    st.caption("Memoire Master — Prevision de la qualite de l'air en Belgique | XGBoost + LSTM | 2025")

if __name__ == "__main__":
    main()
