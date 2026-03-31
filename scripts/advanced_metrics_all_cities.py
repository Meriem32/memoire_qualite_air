"""
SCRIPT : MÉTRIQUES AVANCÉES (MAPE + DIRECTION ACCURACY) — 3 VILLES
Description : Calcule MAPE et Direction Accuracy pour XGBoost + LSTM sur
              Bruxelles, Anvers et Liège. ARIMA = baseline (—).
"""

import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# ============================================================================
# CONFIG
# ============================================================================

CITIES = {
    'Bruxelles': 'bruxelles',
    'Anvers':    'anvers',
    'Liège':     'liège',
}
POLLUTANT = 'PM2.5'
HORIZONS  = [1, 6, 24]
SEQ_LEN   = 24

# ============================================================================
# HELPERS
# ============================================================================

def mape(y_true, y_pred):
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def direction_accuracy(y_true, y_pred):
    true_dir = np.diff(y_true) > 0
    pred_dir = np.diff(y_pred) > 0
    return (true_dir == pred_dir).sum() / len(true_dir) * 100

def find_model(patterns):
    for p in patterns:
        if p and os.path.exists(p):
            return p
    return None

# ============================================================================
# XGBOOST
# ============================================================================

def xgboost_metrics(city_name, city_key, train, test):
    print(f"\n  [XGBoost] {city_name}")
    city_safe = city_key.replace('è', 'e').replace('é', 'e')
    exclude   = ['timestamp', POLLUTANT, 'PM2.5', 'PM10', 'NO2', 'O3']
    feature_cols = [c for c in train.columns if c not in exclude]

    results = []
    for horizon in HORIZONS:
        path = find_model([
            f'models/xgboost_{city_key}_pm2.5_h{horizon}.pkl',
            f'models/xgboost_{city_safe}_pm25_{horizon}h.pkl',
            f'models/xgboost_{city_safe}_pm25_{horizon}.pkl',
        ])
        if not path:
            print(f"    H+{horizon}h : modèle introuvable")
            continue

        with open(path, 'rb') as f:
            model = pickle.load(f)

        y_test = test[POLLUTANT].shift(-horizon).iloc[:-horizon]
        X_test = test[feature_cols].iloc[:-horizon]

        if hasattr(model, 'feature_names_in_'):
            for col in model.feature_names_in_:
                if col not in X_test.columns:
                    X_test[col] = 0
            X_test = X_test[model.feature_names_in_]

        y_pred = model.predict(X_test)
        y_true = y_test.values

        rmse_v = np.sqrt(mean_squared_error(y_true, y_pred))
        mae_v  = mean_absolute_error(y_true, y_pred)
        r2_v   = r2_score(y_true, y_pred)
        mape_v = mape(y_true, y_pred)
        dir_v  = direction_accuracy(y_true, y_pred)

        print(f"    H+{horizon}h → MAPE={mape_v:.1f}%  DirAcc={dir_v:.1f}%")
        results.append({
            'Ville': city_name, 'Modèle': 'XGBoost', 'Horizon': f'H+{horizon}h',
            'RMSE': round(rmse_v, 3), 'MAE': round(mae_v, 3), 'R²': round(r2_v, 4),
            'MAPE (%)': round(mape_v, 1), 'Direction Acc. (%)': round(dir_v, 1),
        })
    return results

# ============================================================================
# LSTM
# ============================================================================

def lstm_metrics(city_name, city_key, train, test):
    print(f"\n  [LSTM] {city_name}")
    city_safe = city_key.replace('è', 'e').replace('é', 'e')

    try:
        from tensorflow.keras.models import load_model
    except ImportError:
        print("    ❌ TensorFlow non disponible")
        return []

    exclude = ['timestamp', POLLUTANT, 'PM2.5', 'PM10', 'NO2', 'O3']
    feature_cols = [c for c in train.columns if c not in exclude]

    X_train_flat = train[feature_cols].values
    X_test_flat  = test[feature_cols].values

    results = []
    for horizon in HORIZONS:
        path = find_model([
            f'models/lstm_{city_key}_pm2.5_h{horizon}.h5',
            f'models/lstm_{city_safe}_pm25_h{horizon}.h5',
            f'models/lstm_{city_safe}_pm2.5_h{horizon}.h5',
        ])
        if not path:
            print(f"    H+{horizon}h : modèle introuvable")
            continue

        # Pipeline identique à 07_lstm.py
        y_train = train[POLLUTANT].values[horizon:]
        y_test  = test[POLLUTANT].values[horizon:]
        Xtr     = X_train_flat[:-horizon]
        Xte     = X_test_flat[:-horizon]

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        Xtr_sc = scaler_X.fit_transform(Xtr)
        Xte_sc = scaler_X.transform(Xte)
        scaler_y.fit(y_train.reshape(-1, 1))

        X_test_seq = np.array([Xte_sc[i-SEQ_LEN:i] for i in range(SEQ_LEN, len(Xte_sc))])
        y_test_fin = y_test[SEQ_LEN:]

        model   = load_model(path, compile=False)
        y_pred_sc   = model.predict(X_test_seq, verbose=0).flatten()
        y_pred_real = scaler_y.inverse_transform(y_pred_sc.reshape(-1, 1)).flatten()

        rmse_v = np.sqrt(mean_squared_error(y_test_fin, y_pred_real))
        mae_v  = mean_absolute_error(y_test_fin, y_pred_real)
        r2_v   = r2_score(y_test_fin, y_pred_real)
        mape_v = mape(y_test_fin, y_pred_real)
        dir_v  = direction_accuracy(y_test_fin, y_pred_real)

        print(f"    H+{horizon}h → MAPE={mape_v:.1f}%  DirAcc={dir_v:.1f}%")
        results.append({
            'Ville': city_name, 'Modèle': 'LSTM', 'Horizon': f'H+{horizon}h',
            'RMSE': round(rmse_v, 3), 'MAE': round(mae_v, 3), 'R²': round(r2_v, 4),
            'MAPE (%)': round(mape_v, 1), 'Direction Acc. (%)': round(dir_v, 1),
        })
    return results

# ============================================================================
# ARIMA — rolling forecast pour calculer toutes les métriques y compris DirAcc
# ============================================================================

ARIMA_SAMPLE = 1000  # points pour le rolling forecast (~10-15 min total)

def arima_metrics(city_name, city_key, train, test):
    """Rolling ARIMA forecast sur ARIMA_SAMPLE points → toutes métriques."""
    print(f"\n  [ARIMA] {city_name}  ({ARIMA_SAMPLE} points rolling)")

    try:
        from statsmodels.tsa.arima.model import ARIMA as _ARIMA
    except ImportError:
        print("    ❌ statsmodels non disponible")
        return []

    series_train = train[POLLUTANT].dropna().values
    series_test  = test[POLLUTANT].dropna().values[:ARIMA_SAMPLE]
    history      = list(series_train[-500:])

    rows = []
    for horizon in HORIZONS:
        print(f"    H+{horizon}h ...", end='', flush=True)
        preds = []
        h = list(history)

        for i in range(len(series_test) - horizon):
            try:
                fit  = _ARIMA(h, order=(1, 1, 1)).fit()
                preds.append(fit.forecast(steps=horizon)[-1])
            except Exception:
                preds.append(h[-1])
            h.append(series_test[i])
            if (i + 1) % 200 == 0:
                print(f" {i+1}", end='', flush=True)

        y_true = series_test[horizon:]
        y_pred = np.array(preds)
        n = min(len(y_true), len(y_pred))
        y_true, y_pred = y_true[:n], y_pred[:n]

        rmse_v = np.sqrt(mean_squared_error(y_true, y_pred))
        mae_v  = mean_absolute_error(y_true, y_pred)
        r2_v   = r2_score(y_true, y_pred)
        mape_v = mape(y_true, y_pred)
        dir_v  = direction_accuracy(y_true, y_pred)

        print(f"  → MAPE={mape_v:.1f}%  DirAcc={dir_v:.1f}%")
        rows.append({
            'Ville': city_name, 'Modèle': 'ARIMA', 'Horizon': f'H+{horizon}h',
            'RMSE': round(rmse_v, 3), 'MAE': round(mae_v, 3), 'R²': round(r2_v, 4),
            'MAPE (%)': round(mape_v, 1), 'Direction Acc. (%)': round(dir_v, 1),
        })
    return rows

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":

    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')

    print("\n" + "="*65)
    print("  MÉTRIQUES AVANCÉES — XGBoost + LSTM — 3 VILLES — PM2.5")
    print("="*65)

    all_results = []

    for city_name, city_key in CITIES.items():
        train = pd.read_csv(f'data/features/{city_key}_train.csv')
        test  = pd.read_csv(f'data/features/{city_key}_test.csv')
        train['timestamp'] = pd.to_datetime(train['timestamp'])
        test['timestamp']  = pd.to_datetime(test['timestamp'])

        all_results += arima_metrics(city_name, city_key, train, test)
        all_results += xgboost_metrics(city_name, city_key, train, test)
        all_results += lstm_metrics(city_name, city_key, train, test)

    df = pd.DataFrame(all_results)

    # Trier pour un affichage propre
    order_ville   = {'Bruxelles': 0, 'Anvers': 1, 'Liège': 2}
    order_modele  = {'ARIMA': 0, 'XGBoost': 1, 'LSTM': 2}
    order_horizon = {'H+1h': 0, 'H+6h': 1, 'H+24h': 2}
    df['_v'] = df['Ville'].map(order_ville)
    df['_m'] = df['Modèle'].map(order_modele)
    df['_h'] = df['Horizon'].map(order_horizon)
    df = df.sort_values(['_v', '_h', '_m']).drop(columns=['_v', '_m', '_h'])

    df.to_csv('results/advanced_metrics_3cities.csv', index=False)

    print("\n\n" + "="*80)
    print("  TABLEAU FINAL — 3 VILLES — PM2.5")
    print("="*80)
    print(f"\n{'Ville':<12} {'Modèle':<10} {'Horizon':<10} {'RMSE':<8} {'MAE':<8} {'R²':<8} {'MAPE':<8} {'DirAcc'}")
    print("-"*76)

    prev_ville = ''
    for _, row in df.iterrows():
        if row['Ville'] != prev_ville and prev_ville != '':
            print()
        prev_ville = row['Ville']
        mape_str = f"{row['MAPE (%)']:.1f}%" if isinstance(row['MAPE (%)'], (int, float)) else str(row['MAPE (%)'])
        dir_str  = f"{row['Direction Acc. (%)']:.1f}%" if isinstance(row['Direction Acc. (%)'], (int, float)) else str(row['Direction Acc. (%)'])
        print(f"{row['Ville']:<12} {row['Modèle']:<10} {row['Horizon']:<10} "
              f"{row['RMSE']:<8} {row['MAE']:<8} {row['R²']:<8} {mape_str:<8} {dir_str}")

    print(f"\n✅ Sauvegardé : results/advanced_metrics_3cities.csv")
    print("\nNote : Direction Accuracy pour ARIMA = — (modèle baseline, pas de prédictions sauvegardées)")
