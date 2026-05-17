"""
SCRIPT : FUSION + FEATURE ENGINEERING — DONNÉES 2019-2026
Description : Fusionne les données météo + pollution 2019-2026,
              régénère les ~90 features (lags, rolling, cycliques,
              interaction, diff, COVID), sauvegarde train/test splits.
"""

import pandas as pd
import numpy as np
import os

# ============================================================================
# CONFIG
# ============================================================================

CITIES = {
    'Bruxelles': 'bruxelles',
    'Anvers':    'anvers',
    'Liège':     'liege',
}

POLLUTANTS      = ['PM2.5', 'PM10', 'NO2', 'O3']
LAG_HOURS       = [1, 3, 6, 12, 24]
ROLLING_WINDOWS = [3, 6, 12, 24]
TEST_SIZE       = 0.2

# ============================================================================
# FUSION
# ============================================================================

def load_and_merge(city_display, city_safe):
    ircel_path = f'data/raw/ircel_{city_safe}_2019-2026.csv'
    meteo_path = f'data/raw/meteo_{city_safe}_2019-2026.csv'

    for p in [ircel_path, meteo_path]:
        if not os.path.exists(p):
            print(f"  MANQUANT : {p}")
            return None

    df_ircel = pd.read_csv(ircel_path, parse_dates=['timestamp'])
    df_meteo = pd.read_csv(meteo_path, parse_dates=['timestamp'])

    df = df_ircel.merge(df_meteo, on='timestamp', how='inner')
    print(f"  Fusion : {len(df_ircel):,} pollution + {len(df_meteo):,} meteo = {len(df):,} lignes")
    return df

# ============================================================================
# VARIABLES TEMPORELLES (reprises de 03_fusion_data.py)
# ============================================================================

def create_time_features(df):
    df['year']        = df['timestamp'].dt.year
    df['month']       = df['timestamp'].dt.month
    df['day']         = df['timestamp'].dt.day
    df['hour']        = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    df['is_weekend']  = (df['day_of_week'] >= 5).astype(int)
    df['is_rush_hour'] = (
        ((df['hour'] >= 7) & (df['hour'] <= 9)) |
        ((df['hour'] >= 17) & (df['hour'] <= 19))
    ).astype(int)
    df['season'] = df['month'].apply(lambda x:
        1 if x in [12, 1, 2] else
        2 if x in [3, 4, 5] else
        3 if x in [6, 7, 8] else 4
    )
    df['is_covid_period'] = (
        (df['timestamp'] >= pd.Timestamp('2020-03-15')) &
        (df['timestamp'] <= pd.Timestamp('2021-06-30'))
    ).astype(int)
    return df

# ============================================================================
# FEATURE ENGINEERING (reprises de 04_feature_engineering.py)
# ============================================================================

def create_lag_features(df):
    for pol in POLLUTANTS:
        if pol in df.columns:
            for lag in LAG_HOURS:
                df[f'{pol}_lag_{lag}'] = df[pol].shift(lag)
    n = sum(1 for c in df.columns if 'lag' in c)
    print(f"  Lags : {n} features")
    return df

def create_rolling_features(df):
    for pol in POLLUTANTS:
        if pol in df.columns:
            for w in ROLLING_WINDOWS:
                df[f'{pol}_rolling_mean_{w}'] = df[pol].rolling(w, min_periods=1).mean()
                df[f'{pol}_rolling_std_{w}']  = df[pol].rolling(w, min_periods=1).std()
    n = sum(1 for c in df.columns if 'rolling' in c)
    print(f"  Rolling : {n} features")
    return df

def create_cyclical_features(df):
    df['hour_sin']         = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']         = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_of_week_sin']  = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos']  = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin']        = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos']        = np.cos(2 * np.pi * df['month'] / 12)
    df['day_of_year_sin']  = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_of_year_cos']  = np.cos(2 * np.pi * df['day_of_year'] / 365)
    print(f"  Cycliques : 8 features")
    return df

def create_interaction_features(df):
    if 'temperature' in df.columns and 'humidity' in df.columns:
        df['temp_humidity'] = df['temperature'] * df['humidity']
    if 'wind_speed' in df.columns and 'wind_direction' in df.columns:
        df['wind_x'] = df['wind_speed'] * np.cos(np.radians(df['wind_direction']))
        df['wind_y'] = df['wind_speed'] * np.sin(np.radians(df['wind_direction']))
    if 'temperature' in df.columns and 'is_rush_hour' in df.columns:
        df['temp_rush'] = df['temperature'] * df['is_rush_hour']
    if 'precipitation' in df.columns and 'is_weekend' in df.columns:
        df['rain_weekend'] = df['precipitation'] * df['is_weekend']
    print(f"  Interaction : 5 features")
    return df

def create_diff_features(df):
    for pol in POLLUTANTS:
        if pol in df.columns:
            df[f'{pol}_diff_1']       = df[pol].diff()
            df[f'{pol}_pct_change_1'] = df[pol].pct_change()
    n = sum(1 for c in df.columns if 'diff' in c or 'pct_change' in c)
    print(f"  Diff : {n} features")
    return df

# ============================================================================
# PIPELINE COMPLET PAR VILLE
# ============================================================================

def process_city(city_display, city_safe):
    print(f"\n{'='*60}")
    print(f"  {city_display.upper()}")
    print(f"{'='*60}")

    df = load_and_merge(city_display, city_safe)
    if df is None:
        return

    df = df.sort_values('timestamp').reset_index(drop=True)

    # Variables temporelles
    df = create_time_features(df)

    # Features
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_cyclical_features(df)
    df = create_interaction_features(df)
    df = create_diff_features(df)

    # Nettoyage NaN (dus aux lags/rolling)
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"  Nettoyage NaN : {before:,} -> {len(df):,} lignes")
    print(f"  Colonnes totales : {len(df.columns)}")

    # Train/Test split temporel
    split_idx = int(len(df) * (1 - TEST_SIZE))
    train = df.iloc[:split_idx].copy()
    test  = df.iloc[split_idx:].copy()

    print(f"  Train : {len(train):,} lignes  [{train['timestamp'].iloc[0]} -> {train['timestamp'].iloc[-1]}]")
    print(f"  Test  : {len(test):,}  lignes  [{test['timestamp'].iloc[0]} -> {test['timestamp'].iloc[-1]}]")

    # Sauvegarde
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('data/features', exist_ok=True)

    processed_path = f'data/processed/{city_safe}_complete_2019-2026.csv'
    features_path  = f'data/features/{city_safe}_features_2019-2026.csv'
    train_path     = f'data/features/{city_safe}_train.csv'
    test_path      = f'data/features/{city_safe}_test.csv'

    df.to_csv(processed_path, index=False)
    df.to_csv(features_path,  index=False)
    train.to_csv(train_path,  index=False)
    test.to_csv(test_path,    index=False)

    print(f"  Sauvegarde : {processed_path}")
    print(f"  Sauvegarde : {features_path}")
    print(f"  Sauvegarde : {train_path}")
    print(f"  Sauvegarde : {test_path}")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":

    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')

    print("=" * 60)
    print("  FUSION + FEATURE ENGINEERING 2019-2026")
    print("=" * 60)

    for city_display, city_safe in CITIES.items():
        process_city(city_display, city_safe)

    print("\n" + "=" * 60)
    print("  DONE")
    print("  Fichiers mis a jour dans data/features/")
    print("  Le chatbot utilisera maintenant les donnees 2026")
    print("=" * 60)
