"""
SCRIPT : MISE À JOUR DONNÉES MÉTÉO OPEN-METEO
Télécharge les données horaires 2019-2026 pour Bruxelles, Anvers, Liège
"""

import requests
import pandas as pd
import os
from datetime import date

# ============================================================================
# CONFIG
# ============================================================================

CITIES = {
    'bruxelles': {'lat': 50.85, 'lon': 4.35},
    'liège':     {'lat': 50.63, 'lon': 5.57},
    'anvers':    {'lat': 51.22, 'lon': 4.40},
}

START_DATE = '2019-01-01'
END_DATE   = date.today().strftime('%Y-%m-%d')   # aujourd'hui automatiquement

VARIABLES  = [
    'temperature_2m',
    'relative_humidity_2m',
    'wind_speed_10m',
    'wind_direction_10m',
    'precipitation',
    'pressure_msl',
]

RENAME = {
    'temperature_2m':       'temperature',
    'relative_humidity_2m': 'humidity',
    'wind_speed_10m':       'wind_speed',
    'wind_direction_10m':   'wind_direction',
    'precipitation':        'precipitation',
    'pressure_msl':         'pressure',
}

OUTPUT_DIR = 'data/raw'

# ============================================================================
# TÉLÉCHARGEMENT
# ============================================================================

def download_city(city_name, lat, lon):
    print(f"\n  {city_name.upper()}  ({lat}, {lon})")
    print(f"  Periode : {START_DATE} -> {END_DATE}")

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        'latitude':        lat,
        'longitude':       lon,
        'start_date':      START_DATE,
        'end_date':        END_DATE,
        'hourly':          ','.join(VARIABLES),
        'timezone':        'Europe/Brussels',
        'wind_speed_unit': 'kmh',
    }

    response = requests.get(url, params=params, timeout=60)

    if response.status_code != 200:
        print(f"  ERREUR {response.status_code} : {response.text[:200]}")
        return None

    data = response.json()
    hourly = data.get('hourly', {})

    if 'time' not in hourly:
        print("  ERREUR : pas de données dans la réponse")
        return None

    df = pd.DataFrame({'timestamp': hourly['time']})
    for var in VARIABLES:
        if var in hourly:
            df[var] = hourly[var]

    df.rename(columns=RENAME, inplace=True)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Sauvegarder
    city_safe = city_name.replace('è', 'e').replace('é', 'e')
    out_path  = f"{OUTPUT_DIR}/meteo_{city_safe}_2019-2026.csv"
    df.to_csv(out_path, index=False)

    print(f"  {len(df):,} lignes | {df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]}")
    print(f"  Sauvegardé : {out_path}")
    return df

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":

    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  MISE À JOUR MÉTÉO — Open-Meteo Archive API")
    print(f"  Jusqu'à : {END_DATE}")
    print("=" * 60)

    results = {}
    for city_name, coords in CITIES.items():
        df = download_city(city_name, coords['lat'], coords['lon'])
        if df is not None:
            results[city_name] = df

    print(f"\n{'='*60}")
    print(f"  RÉSUMÉ : {len(results)}/{len(CITIES)} villes téléchargées")
    for city, df in results.items():
        print(f"  {city:<12} : {len(df):,} lignes")
    print(f"\n  Prochaine étape : relancer le feature engineering")
    print(f"  python scripts/04_feature_engineering.py")
    print("=" * 60)
