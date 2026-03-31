"""
SCRIPT : CALCUL DU MAPE POUR ARIMA ET LSTM
Description : Calcule le MAPE manquant pour ARIMA et LSTM (Bruxelles - PM2.5)
              - LSTM  : via modèles sauvegardés (.h5) + re-préparation des données
              - ARIMA : rolling forecast sur sous-échantillon (500 points)
"""

import pandas as pd
import numpy as np
import warnings
import os
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ============================================================================
# CONFIGURATION
# ============================================================================

CITY      = 'Bruxelles'
POLLUTANT = 'PM2.5'
HORIZONS  = [1, 6, 24]
SEQ_LEN   = 24   # même valeur que dans 07_lstm.py
ARIMA_SAMPLE = 500  # nb de points pour estimer le MAPE ARIMA (rolling forecast)

TRAIN_FILE = f'data/features/{CITY.lower()}_train.csv'
TEST_FILE  = f'data/features/{CITY.lower()}_test.csv'

# ============================================================================
# HELPERS
# ============================================================================

def mape(y_true, y_pred):
    """MAPE en %, ignore les y_true == 0"""
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# ============================================================================
# 1. MAPE LSTM
# ============================================================================

def compute_lstm_mape():
    print("\n" + "="*60)
    print("  MAPE LSTM")
    print("="*60)

    try:
        import tensorflow as tf
        from tensorflow.keras.models import load_model
    except ImportError:
        print("❌ TensorFlow non disponible — pip install tensorflow")
        return {}

    train = pd.read_csv(TRAIN_FILE)
    test  = pd.read_csv(TEST_FILE)
    train['timestamp'] = pd.to_datetime(train['timestamp'])
    test['timestamp']  = pd.to_datetime(test['timestamp'])

    exclude = ['timestamp', 'PM2.5', 'PM10', 'NO2', 'O3']
    feature_cols = [c for c in train.columns if c not in exclude]

    results = {}

    for horizon in HORIZONS:
        print(f"\n  Horizon H+{horizon}h ...")

        model_path = f'models/lstm_{CITY.lower()}_{POLLUTANT.lower().replace(".", "")}_{horizon}.h5'
        model_path2 = f'models/lstm_bruxelles_pm2.5_h{horizon}.h5'

        path = model_path2 if os.path.exists(model_path2) else model_path
        if not os.path.exists(path):
            print(f"   ❌ Modèle introuvable : {path}")
            continue

        # ---- Même pipeline que 07_lstm.py ----
        X_train_flat = train[feature_cols].values
        X_test_flat  = test[feature_cols].values
        y_train = train[POLLUTANT].values
        y_test  = test[POLLUTANT].values

        y_train = y_train[horizon:]
        y_test  = y_test[horizon:]
        X_train_flat = X_train_flat[:-horizon]
        X_test_flat  = X_test_flat[:-horizon]

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train_flat)
        X_test_scaled  = scaler_X.transform(X_test_flat)
        scaler_y.fit(y_train.reshape(-1, 1))

        # Séquences test
        sequences, _ = [], []
        for i in range(SEQ_LEN, len(X_test_scaled)):
            sequences.append(X_test_scaled[i - SEQ_LEN:i])
        X_test_seq = np.array(sequences)

        y_test_final = y_test[SEQ_LEN:]

        # Prédiction
        model = load_model(path, compile=False)
        y_pred_scaled = model.predict(X_test_seq, verbose=0).flatten()
        y_pred_real   = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

        mape_val = mape(y_test_final, y_pred_real)
        rmse_val = np.sqrt(mean_squared_error(y_test_final, y_pred_real))
        mae_val  = mean_absolute_error(y_test_final, y_pred_real)
        r2_val   = r2_score(y_test_final, y_pred_real)

        print(f"   RMSE={rmse_val:.3f}  MAE={mae_val:.3f}  R²={r2_val:.4f}  MAPE={mape_val:.1f}%")
        results[horizon] = mape_val

    return results


# ============================================================================
# 2. MAPE ARIMA  (rolling sur sous-échantillon)
# ============================================================================

def compute_arima_mape():
    print("\n" + "="*60)
    print("  MAPE ARIMA  (rolling forecast, ~500 points)")
    print("="*60)

    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError:
        print("❌ statsmodels non disponible — pip install statsmodels")
        return {}

    train = pd.read_csv(TRAIN_FILE)
    test  = pd.read_csv(TEST_FILE)
    train['timestamp'] = pd.to_datetime(train['timestamp'])
    test['timestamp']  = pd.to_datetime(test['timestamp'])

    # Utiliser les dernières valeurs du train + début du test
    series_train = train[POLLUTANT].dropna().values
    series_test  = test[POLLUTANT].dropna().values[:ARIMA_SAMPLE]

    results = {}
    history = list(series_train[-500:])  # garder les 500 derniers pour initialiser

    print(f"\n  Fitting ARIMA(1,1,1) en rolling sur {ARIMA_SAMPLE} points...")

    for horizon in HORIZONS:
        print(f"\n  Horizon H+{horizon}h ...")
        preds = []
        h = list(history)  # copie locale

        for i in range(len(series_test) - horizon):
            try:
                model = ARIMA(h, order=(1, 1, 1))
                fit   = model.fit()
                forecast = fit.forecast(steps=horizon)
                preds.append(forecast[-1])
            except Exception:
                preds.append(h[-1])  # fallback = dernière valeur

            h.append(series_test[i])

            if (i + 1) % 100 == 0:
                print(f"      {i+1}/{len(series_test)-horizon}")

        y_true = series_test[horizon:]
        y_pred = np.array(preds)

        n = min(len(y_true), len(y_pred))
        y_true, y_pred = y_true[:n], y_pred[:n]

        mape_val = mape(y_true, y_pred)
        rmse_val = np.sqrt(mean_squared_error(y_true, y_pred))
        mae_val  = mean_absolute_error(y_true, y_pred)
        r2_val   = r2_score(y_true, y_pred)

        print(f"   RMSE={rmse_val:.3f}  MAE={mae_val:.3f}  R²={r2_val:.4f}  MAPE={mape_val:.1f}%")
        results[horizon] = mape_val

    return results


# ============================================================================
# 3. MISE À JOUR DES FICHIERS DE RÉSULTATS
# ============================================================================

def update_results(lstm_mape, arima_mape):
    print("\n" + "="*60)
    print("  MISE À JOUR DES FICHIERS DE RÉSULTATS")
    print("="*60)

    horizon_map = {1: 'h1', 6: 'h6', 24: 'h24'}

    # --- LSTM ---
    lstm_file = 'results/results_lstm_bruxelles_pm2.5.csv'
    if os.path.exists(lstm_file) and lstm_mape:
        df = pd.read_csv(lstm_file)
        if 'MAPE' not in df.columns:
            df['MAPE'] = None
        for h, val in lstm_mape.items():
            label = horizon_map[h]
            df.loc[df['Horizon'] == label, 'MAPE'] = round(val, 1)
        df.to_csv(lstm_file, index=False)
        print(f"   ✅ {lstm_file} mis à jour")

    # --- ARIMA ---
    arima_file = 'results/results_arima_bruxelles_pm2.5.csv'
    if os.path.exists(arima_file) and arima_mape:
        df = pd.read_csv(arima_file)
        if 'MAPE' not in df.columns:
            df['MAPE'] = None
        for h, val in arima_mape.items():
            label = horizon_map[h]
            df.loc[df['Horizon'] == label, 'MAPE'] = round(val, 1)
        df.to_csv(arima_file, index=False)
        print(f"   ✅ {arima_file} mis à jour")

    # --- Tableau récapitulatif ---
    print("\n  TABLEAU FINAL :")
    print(f"{'Modèle':<10} {'Horizon':<8} {'RMSE':<8} {'MAE':<8} {'R²':<8} {'MAPE':<8}")
    print("-" * 54)

    arima_df = pd.read_csv('results/results_arima_bruxelles_pm2.5.csv')
    xgb_df   = pd.read_csv('results/results_xgboost_bruxelles_pm2.5.csv')
    lstm_df  = pd.read_csv('results/results_lstm_bruxelles_pm2.5.csv')

    for label, h in [('h1', 1), ('h6', 6), ('h24', 24)]:
        # ARIMA
        row = arima_df[arima_df['Horizon'] == label]
        if not row.empty:
            mape_str = f"{row['MAPE'].values[0]:.1f}%" if 'MAPE' in row.columns and not pd.isna(row['MAPE'].values[0]) else "—"
            print(f"{'ARIMA':<10} {'H+'+str(h)+'h':<8} {row['RMSE'].values[0]:<8} {row['MAE'].values[0]:<8} {row['R²'].values[0]:<8} {mape_str}")

        # XGBoost
        xrow = xgb_df[xgb_df['Horizon'] == label] if 'Horizon' in xgb_df.columns else pd.DataFrame()
        if not xrow.empty:
            mape_str = f"{xrow['MAPE'].values[0]:.1f}%" if 'MAPE' in xrow.columns and not pd.isna(xrow['MAPE'].values[0]) else "—"
            print(f"{'XGBoost':<10} {'H+'+str(h)+'h':<8} {xrow['RMSE_test'].values[0]:<8} {xrow['MAE_test'].values[0]:<8} {xrow['R²_test'].values[0]:<8} {mape_str}")

        # LSTM
        lrow = lstm_df[lstm_df['Horizon'] == label]
        if not lrow.empty:
            mape_str = f"{lrow['MAPE'].values[0]:.1f}%" if 'MAPE' in lrow.columns and not pd.isna(lrow['MAPE'].values[0]) else "—"
            print(f"{'LSTM':<10} {'H+'+str(h)+'h':<8} {lrow['RMSE_test'].values[0]:<8} {lrow['MAE_test'].values[0]:<8} {lrow['R²_test'].values[0]:<8} {mape_str}")

        print()


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":

    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')

    print("\n" + "="*60)
    print("  CALCUL MAPE — ARIMA & LSTM — Bruxelles PM2.5")
    print("="*60)

    print("\nQue voulez-vous calculer ?")
    print("1. LSTM seulement  (~2 min)")
    print("2. ARIMA seulement (~5-10 min)")
    print("3. Les deux        (~15 min)")
    choice = input("\nVotre choix (1/2/3) : ").strip()

    lstm_mape  = {}
    arima_mape = {}

    if choice in ('1', '3'):
        lstm_mape = compute_lstm_mape()

    if choice in ('2', '3'):
        arima_mape = compute_arima_mape()

    update_results(lstm_mape, arima_mape)

    print("\n✅ Terminé !")
