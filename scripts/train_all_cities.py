"""
SCRIPT : ENTRAÎNEMENT XGBoost + LSTM POUR TOUTES LES VILLES
Description : Entraîne les modèles pour Anvers et Liège (Bruxelles déjà fait)
              et génère le tableau comparatif complet des 3 villes
"""

import pandas as pd
import numpy as np
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

import xgboost as xgb
from xgboost import XGBRegressor

# ============================================================================
# CONFIGURATION
# ============================================================================

CITIES    = ['Bruxelles', 'Anvers', 'Liège']
POLLUTANT = 'PM2.5'
HORIZONS  = [1, 6, 24]

XGBOOST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
    'n_jobs': -1
}

# ============================================================================
# HELPERS
# ============================================================================

def mape(y_true, y_pred):
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def load_data(city):
    train_file = f'data/features/{city.lower()}_train.csv'
    test_file  = f'data/features/{city.lower()}_test.csv'
    if not os.path.exists(train_file):
        # Essai avec accent
        city_lower = city.lower().replace('è', 'è')
        train_file = f'data/features/{city_lower}_train.csv'
        test_file  = f'data/features/{city_lower}_test.csv'
    train = pd.read_csv(train_file)
    test  = pd.read_csv(test_file)
    train['timestamp'] = pd.to_datetime(train['timestamp'])
    test['timestamp']  = pd.to_datetime(test['timestamp'])
    return train, test

def prepare_features(train, test, pollutant, horizon):
    exclude = ['timestamp', pollutant, 'PM2.5', 'PM10', 'NO2', 'O3']
    feature_cols = [c for c in train.columns if c not in exclude]
    y_train = train[pollutant].shift(-horizon).iloc[:-horizon]
    y_test  = test[pollutant].shift(-horizon).iloc[:-horizon]
    X_train = train[feature_cols].iloc[:-horizon]
    X_test  = test[feature_cols].iloc[:-horizon]
    return X_train, X_test, y_train, y_test, feature_cols

# ============================================================================
# XGBoost
# ============================================================================

def train_xgboost_city(city):
    print(f"\n{'='*60}")
    print(f"  XGBoost — {city.upper()}")
    print(f"{'='*60}")

    train, test = load_data(city)
    results = []

    for horizon in HORIZONS:
        print(f"\n  Horizon H+{horizon}h ...")
        X_train, X_test, y_train, y_test, feature_cols = prepare_features(
            train, test, POLLUTANT, horizon
        )

        model = XGBRegressor(**XGBOOST_PARAMS)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        y_train_pred = model.predict(X_train)
        y_test_pred  = model.predict(X_test)

        rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
        rmse_test  = np.sqrt(mean_squared_error(y_test,  y_test_pred))
        mae_test   = mean_absolute_error(y_test, y_test_pred)
        r2_test    = r2_score(y_test, y_test_pred)
        mape_test  = mape(y_test.values, y_test_pred)

        print(f"   RMSE={rmse_test:.3f}  MAE={mae_test:.3f}  R²={r2_test:.4f}  MAPE={mape_test:.1f}%")

        # Sauvegarder le modèle
        city_key = city.lower().replace('è', 'e').replace('é', 'e')
        model_path = f'models/xgboost_{city_key}_{POLLUTANT.lower().replace(".", "")}_{horizon}h.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)

        results.append({
            'Ville': city,
            'Modèle': 'XGBoost',
            'Horizon': f'H+{horizon}h',
            'RMSE': round(rmse_test, 3),
            'MAE': round(mae_test, 3),
            'R²': round(r2_test, 4),
            'MAPE': round(mape_test, 1)
        })

    return results


# ============================================================================
# LSTM
# ============================================================================

def train_lstm_city(city):
    print(f"\n{'='*60}")
    print(f"  LSTM — {city.upper()}")
    print(f"{'='*60}")

    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
    except ImportError:
        print("❌ TensorFlow non disponible")
        return []

    SEQ_LEN = 24
    train, test = load_data(city)

    exclude = ['timestamp', POLLUTANT, 'PM2.5', 'PM10', 'NO2', 'O3']
    feature_cols = [c for c in train.columns if c not in exclude]

    results = []

    for horizon in HORIZONS:
        print(f"\n  Horizon H+{horizon}h ...")

        X_train_flat = train[feature_cols].values
        X_test_flat  = test[feature_cols].values
        y_train = train[POLLUTANT].values[horizon:]
        y_test  = test[POLLUTANT].values[horizon:]
        X_train_flat = X_train_flat[:-horizon]
        X_test_flat  = X_test_flat[:-horizon]

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        X_train_sc = scaler_X.fit_transform(X_train_flat)
        X_test_sc  = scaler_X.transform(X_test_flat)
        scaler_y.fit(y_train.reshape(-1, 1))
        y_train_sc = scaler_y.transform(y_train.reshape(-1, 1)).flatten()

        # Séquences
        def make_seq(X, seq_len):
            return np.array([X[i-seq_len:i] for i in range(seq_len, len(X))])

        X_train_seq = make_seq(X_train_sc, SEQ_LEN)
        X_test_seq  = make_seq(X_test_sc,  SEQ_LEN)
        y_train_seq = y_train_sc[SEQ_LEN:]
        y_test_seq  = y_test[SEQ_LEN:]

        # Modèle
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(SEQ_LEN, X_train_seq.shape[2])),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])

        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        model.fit(
            X_train_seq, y_train_seq,
            epochs=50, batch_size=32,
            validation_split=0.1,
            callbacks=[es],
            verbose=0
        )

        y_pred_sc   = model.predict(X_test_seq, verbose=0).flatten()
        y_pred_real = scaler_y.inverse_transform(y_pred_sc.reshape(-1, 1)).flatten()

        rmse_test = np.sqrt(mean_squared_error(y_test_seq, y_pred_real))
        mae_test  = mean_absolute_error(y_test_seq, y_pred_real)
        r2_test   = r2_score(y_test_seq, y_pred_real)
        mape_test = mape(y_test_seq, y_pred_real)

        print(f"   RMSE={rmse_test:.3f}  MAE={mae_test:.3f}  R²={r2_test:.4f}  MAPE={mape_test:.1f}%")

        # Sauvegarder
        city_key = city.lower().replace('è', 'e').replace('é', 'e')
        model.save(f'models/lstm_{city_key}_pm25_h{horizon}.h5')

        results.append({
            'Ville': city,
            'Modèle': 'LSTM',
            'Horizon': f'H+{horizon}h',
            'RMSE': round(rmse_test, 3),
            'MAE': round(mae_test, 3),
            'R²': round(r2_test, 4),
            'MAPE': round(mape_test, 1)
        })

    return results


# ============================================================================
# ARIMA (sous-échantillon rapide)
# ============================================================================

def compute_arima_city(city):
    print(f"\n{'='*60}")
    print(f"  ARIMA — {city.upper()}  (500 points)")
    print(f"{'='*60}")

    from statsmodels.tsa.arima.model import ARIMA

    train, test = load_data(city)
    series_train = train[POLLUTANT].dropna().values
    series_test  = test[POLLUTANT].dropna().values[:500]
    history = list(series_train[-500:])

    results = []

    for horizon in HORIZONS:
        print(f"\n  Horizon H+{horizon}h ...")
        preds = []
        h = list(history)

        for i in range(len(series_test) - horizon):
            try:
                fit = ARIMA(h, order=(1, 1, 1)).fit()
                preds.append(fit.forecast(steps=horizon)[-1])
            except Exception:
                preds.append(h[-1])
            h.append(series_test[i])

        y_true = series_test[horizon:]
        y_pred = np.array(preds)
        n = min(len(y_true), len(y_pred))
        y_true, y_pred = y_true[:n], y_pred[:n]

        rmse_v = np.sqrt(mean_squared_error(y_true, y_pred))
        mae_v  = mean_absolute_error(y_true, y_pred)
        r2_v   = r2_score(y_true, y_pred)
        mape_v = mape(y_true, y_pred)

        print(f"   RMSE={rmse_v:.3f}  MAE={mae_v:.3f}  R²={r2_v:.4f}  MAPE={mape_v:.1f}%")

        results.append({
            'Ville': city,
            'Modèle': 'ARIMA',
            'Horizon': f'H+{horizon}h',
            'RMSE': round(rmse_v, 3),
            'MAE': round(mae_v, 3),
            'R²': round(r2_v, 4),
            'MAPE': round(mape_v, 1)
        })

    return results


# ============================================================================
# TABLEAU FINAL
# ============================================================================

def print_table(all_results):
    df = pd.DataFrame(all_results)
    df.to_csv('results/comparison_3cities.csv', index=False)
    print("\n\n" + "="*80)
    print("  TABLEAU COMPARATIF — 3 VILLES — PM2.5")
    print("="*80)
    print(f"\n{'Ville':<12} {'Modèle':<10} {'Horizon':<10} {'RMSE':<8} {'MAE':<8} {'R²':<8} {'MAPE':<8}")
    print("-"*66)
    for _, row in df.iterrows():
        mape_str = f"{row['MAPE']:.1f}%" if isinstance(row['MAPE'], (int, float)) and not pd.isna(row['MAPE']) else str(row['MAPE'])
        print(f"{row['Ville']:<12} {row['Modèle']:<10} {row['Horizon']:<10} "
              f"{row['RMSE']:<8} {row['MAE']:<8} {row['R²']:<8} {mape_str}")
    print("\n✅ Sauvegardé : results/comparison_3cities.csv")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":

    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')

    print("\n" + "="*60)
    print("  ENTRAÎNEMENT TOUTES VILLES — PM2.5")
    print("="*60)
    print("\nQue voulez-vous faire ?")
    print("1. XGBoost seulement         (~5 min)")
    print("2. XGBoost + LSTM            (~30-40 min)")
    print("3. XGBoost + LSTM + ARIMA    (~50 min)")
    choice = input("\nVotre choix (1/2/3) : ").strip()

    all_results = []

    # --- Récupérer résultats Bruxelles existants ---
    print("\n  Chargement résultats Bruxelles existants...")
    bxl_xgb  = pd.read_csv('results/results_xgboost_bruxelles_pm2.5.csv')
    bxl_lstm = pd.read_csv('results/results_lstm_bruxelles_pm2.5.csv')
    bxl_arima= pd.read_csv('results/results_arima_bruxelles_pm2.5.csv')

    horizon_map = {'h1': 'H+1h', 'h6': 'H+6h', 'h24': 'H+24h'}

    for _, row in bxl_xgb.iterrows():
        all_results.append({
            'Ville': 'Bruxelles', 'Modèle': 'XGBoost',
            'Horizon': horizon_map.get(row['Horizon'], row['Horizon']),
            'RMSE': row['RMSE_test'], 'MAE': row['MAE_test'],
            'R²': row['R²_test'],
            'MAPE': row.get('MAPE', '—')
        })
    for _, row in bxl_lstm.iterrows():
        all_results.append({
            'Ville': 'Bruxelles', 'Modèle': 'LSTM',
            'Horizon': horizon_map.get(row['Horizon'], row['Horizon']),
            'RMSE': row['RMSE_test'], 'MAE': row['MAE_test'],
            'R²': row['R²_test'],
            'MAPE': row.get('MAPE', '—')
        })
    for _, row in bxl_arima.iterrows():
        all_results.append({
            'Ville': 'Bruxelles', 'Modèle': 'ARIMA',
            'Horizon': horizon_map.get(row['Horizon'], row['Horizon']),
            'RMSE': row['RMSE'], 'MAE': row['MAE'],
            'R²': row['R²'],
            'MAPE': row.get('MAPE', '—')
        })

    # --- Anvers et Liège ---
    for city in ['Anvers', 'Liège']:
        all_results += train_xgboost_city(city)

        if choice in ('2', '3'):
            all_results += train_lstm_city(city)

        if choice == '3':
            all_results += compute_arima_city(city)

    print_table(all_results)
    print("\n✅ Terminé !")
