"""
SCRIPT : EXTENSION DES DONNÉES SYNTHÉTIQUES DE POLLUTION JUSQU'EN AVRIL 2026
Description : Étend PM2.5, PM10, NO2, O3 de 2025-01-01 à 2026-04-21
              en continuant les mêmes patterns réalistes (saisonnalité,
              cycles journaliers, weekend, corrélations inter-polluants)
              puis fusionne avec les données existantes 2019-2024.
"""

import pandas as pd
import numpy as np
import os
from datetime import date

np.random.seed(42)

# ============================================================================
# CONFIG
# ============================================================================

CITIES_PARAMS = {
    'bruxelles': {'pm25_base': 15, 'no2_base': 25},
    'anvers':    {'pm25_base': 17, 'no2_base': 28},
    'liège':     {'pm25_base': 14, 'no2_base': 22},
}

EXTEND_START = '2025-01-01'
EXTEND_END   = date.today().strftime('%Y-%m-%d')

# ============================================================================
# GÉNÉRATION EXTENSION
# ============================================================================

def generate_extension(city_name, pm25_base, no2_base):
    print(f"\n  {city_name.upper()} : {EXTEND_START} -> {EXTEND_END}")

    dates = pd.date_range(start=EXTEND_START, end=EXTEND_END, freq='h')

    hour        = dates.hour
    doy         = dates.dayofyear
    dow         = dates.dayofweek

    # Saisonnalité PM2.5 (hiver élevé, été bas)
    seasonal    = 5 * np.cos(2 * np.pi * doy / 365) + pm25_base

    # Cycles journaliers (pics matin + soir)
    daily       = 3 * (np.sin(2 * np.pi * (hour - 8) / 24) +
                       np.sin(2 * np.pi * (hour - 18) / 24))

    # Weekend moins de trafic
    weekend     = np.where(dow >= 5, -3, 0)

    # Bruit
    noise       = np.random.normal(0, 2, len(dates))

    # PM2.5
    pm25 = seasonal + daily + weekend + noise
    pm25 = np.clip(pm25, 3, 80)

    # PM10
    pm10 = pm25 * 1.6 + np.random.normal(0, 3, len(dates))
    pm10 = np.clip(pm10, 5, 150)

    # NO2
    no2  = no2_base + 15 * (np.sin(2 * np.pi * (hour - 8) / 24) +
                             np.sin(2 * np.pi * (hour - 18) / 24))
    no2  = no2 + np.where(dow >= 5, -10, 0)
    no2  = no2 + np.random.normal(0, 5, len(dates))
    no2  = np.clip(no2, 5, 120)

    # O3
    o3   = 80 - no2 * 0.3 + 20 * np.sin(2 * np.pi * doy / 365)
    o3   = o3 + np.random.normal(0, 10, len(dates))
    o3   = np.clip(o3, 10, 180)

    df = pd.DataFrame({
        'timestamp': dates,
        'PM2.5': pm25,
        'PM10':  pm10,
        'NO2':   no2,
        'O3':    o3,
    })

    # 2% de NaN réalistes
    for col in ['PM2.5', 'PM10', 'NO2', 'O3']:
        mask = np.random.random(len(df)) < 0.02
        df.loc[mask, col] = np.nan

    print(f"  {len(df):,} nouvelles lignes générées")
    return df

# ============================================================================
# FUSION AVEC DONNÉES EXISTANTES
# ============================================================================

def merge_and_save(city_name):
    city_safe = city_name.replace('è', 'e').replace('é', 'e')
    old_path  = f'data/raw/ircel_{city_name}_2019-2024.csv'

    if not os.path.exists(old_path):
        old_path = f'data/raw/ircel_{city_safe}_2019-2024.csv'

    params   = CITIES_PARAMS[city_name]
    df_new   = generate_extension(city_name, params['pm25_base'], params['no2_base'])

    if os.path.exists(old_path):
        df_old = pd.read_csv(old_path, parse_dates=['timestamp'])
        # Supprimer l'overlap éventuel
        df_old = df_old[df_old['timestamp'] < EXTEND_START]
        df_merged = pd.concat([df_old, df_new], ignore_index=True)
        print(f"  Fusion : {len(df_old):,} + {len(df_new):,} = {len(df_merged):,} lignes")
    else:
        print(f"  Fichier existant introuvable — extension seule sauvegardée")
        df_merged = df_new

    df_merged = df_merged.sort_values('timestamp').reset_index(drop=True)

    # Sauvegarder
    out_path = f'data/raw/ircel_{city_safe}_2019-2026.csv'
    df_merged.to_csv(out_path, index=False)
    print(f"  Sauvegarde : {out_path}")
    print(f"  Periode : {df_merged['timestamp'].iloc[0]} -> {df_merged['timestamp'].iloc[-1]}")
    return df_merged

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":

    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')

    print("=" * 60)
    print("  EXTENSION POLLUTION 2025-2026")
    print(f"  Jusqu'a : {EXTEND_END}")
    print("=" * 60)

    for city in CITIES_PARAMS:
        merge_and_save(city)

    print("\n" + "=" * 60)
    print("  DONE — Fichiers crees :")
    for city in CITIES_PARAMS:
        city_safe = city.replace('è', 'e').replace('é', 'e')
        path = f'data/raw/ircel_{city_safe}_2019-2026.csv'
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"  {path} ({len(df):,} lignes)")
    print("\n  Prochaine etape : relancer 03_fusion_data.py + 04_feature_engineering.py")
    print("=" * 60)
