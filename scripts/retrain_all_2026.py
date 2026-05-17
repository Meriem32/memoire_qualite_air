"""
SCRIPT : REENTRANEMENT COMPLET — XGBoost + LSTM + ARIMA
         3 villes (Bruxelles, Anvers, Liege) × 3 horizons (1h, 6h, 24h)
         Donnees : 2019-2026 (features regenerees)
"""

import pandas as pd
import numpy as np
import os
import pickle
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
    'Liege':     'liege',
}

POLLUTANT = 'PM2.5'
HORIZONS  = [1, 6, 24]

XGBOOST_PARAMS = {
    'n_estimators':    300,
    'max_depth':       6,
    'learning_rate':   0.05,
    'subsample':       0.8,
    'colsample_bytree':0.8,
    'random_state':    42,
    'n_jobs':         -1,
}

LSTM_SEQ_LEN = 24
LSTM_UNITS   = 64
LSTM_DROPOUT = 0.2
LSTM_EPOCHS  = 60
LSTM_BATCH   = 64
ARIMA_SAMPLE = 1500   # points pour rolling ARIMA

EXCLUDE_COLS = ['timestamp', 'PM2.5', 'PM10', 'NO2', 'O3']

os.makedirs('models',  exist_ok=True)
os.makedirs('results', exist_ok=True)

# ============================================================================
# HELPERS METRIQUES
# ============================================================================

def metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    true_dir = np.diff(y_true) > 0
    pred_dir = np.diff(y_pred) > 0
    dir_acc  = float((true_dir == pred_dir).sum() / len(true_dir) * 100)
    return dict(RMSE=round(rmse,3), MAE=round(mae,3), R2=round(r2,4),
                MAPE=round(mape,1), DirAcc=round(dir_acc,1))

# ============================================================================
# CHARGEMENT
# ============================================================================

def load_data(city_key):
    train = pd.read_csv(f'data/features/{city_key}_train.csv', parse_dates=['timestamp'])
    test  = pd.read_csv(f'data/features/{city_key}_test.csv',  parse_dates=['timestamp'])
    train = train.sort_values('timestamp').reset_index(drop=True)
    test  = test.sort_values('timestamp').reset_index(drop=True)
    return train, test

def feature_cols(df):
    return [c for c in df.columns if c not in EXCLUDE_COLS]

# ============================================================================
# XGBOOST
# ============================================================================

def train_xgboost_city(city_name, city_key):
    from xgboost import XGBRegressor
    print(f"\n  [XGBoost] {city_name}")
    train, test = load_data(city_key)
    fcols = feature_cols(train)
    rows  = []

    for h in HORIZONS:
        y_train = train[POLLUTANT].shift(-h).iloc[:-h].values
        y_test  = test[POLLUTANT].shift(-h).iloc[:-h].values
        X_train = train[fcols].iloc[:-h].values
        X_test  = test[fcols].iloc[:-h].values

        model = XGBRegressor(**XGBOOST_PARAMS)
        model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  verbose=False)

        y_pred = model.predict(X_test)
        m = metrics(y_test, y_pred)
        print(f"    H+{h}h  RMSE={m['RMSE']}  MAE={m['MAE']}  R2={m['R2']}  MAPE={m['MAPE']}%  DirAcc={m['DirAcc']}%")

        path = f'models/xgboost_{city_key}_pm2.5_h{h}.pkl'
        with open(path, 'wb') as f:
            pickle.dump(model, f)

        rows.append({'Ville': city_name, 'Modele': 'XGBoost', 'Horizon': f'H+{h}h', **m})

    return rows

# ============================================================================
# LSTM
# ============================================================================

def build_lstm(input_shape):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    model = Sequential([
        LSTM(LSTM_UNITS, return_sequences=True, input_shape=input_shape),
        Dropout(LSTM_DROPOUT),
        LSTM(LSTM_UNITS // 2, return_sequences=False),
        Dropout(LSTM_DROPOUT),
        Dense(32, activation='relu'),
        Dense(1),
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def train_lstm_city(city_name, city_key):
    from tensorflow.keras.callbacks import EarlyStopping
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')

    print(f"\n  [LSTM] {city_name}")
    train, test = load_data(city_key)
    fcols = feature_cols(train)
    rows  = []

    X_tr_flat = train[fcols].values
    X_te_flat = test[fcols].values

    for h in HORIZONS:
        y_train = train[POLLUTANT].values[h:]
        y_test  = test[POLLUTANT].values[h:]
        Xtr     = X_tr_flat[:-h]
        Xte     = X_te_flat[:-h]

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        Xtr_sc   = scaler_X.fit_transform(Xtr)
        Xte_sc   = scaler_X.transform(Xte)
        scaler_y.fit(y_train.reshape(-1, 1))
        ytr_sc   = scaler_y.transform(y_train.reshape(-1, 1)).flatten()

        # Sequences
        def make_seq(X):
            return np.array([X[i-LSTM_SEQ_LEN:i] for i in range(LSTM_SEQ_LEN, len(X))])

        X_tr_seq = make_seq(Xtr_sc)
        X_te_seq = make_seq(Xte_sc)
        ytr_seq  = ytr_sc[LSTM_SEQ_LEN:]
        yte_real = y_test[LSTM_SEQ_LEN:]

        model = build_lstm((LSTM_SEQ_LEN, X_tr_seq.shape[2]))
        es    = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)

        model.fit(X_tr_seq, ytr_seq,
                  epochs=LSTM_EPOCHS,
                  batch_size=LSTM_BATCH,
                  validation_split=0.1,
                  callbacks=[es],
                  verbose=0)

        y_pred_sc   = model.predict(X_te_seq, verbose=0).flatten()
        y_pred_real = scaler_y.inverse_transform(y_pred_sc.reshape(-1,1)).flatten()

        m = metrics(yte_real, y_pred_real)
        print(f"    H+{h}h  RMSE={m['RMSE']}  MAE={m['MAE']}  R2={m['R2']}  MAPE={m['MAPE']}%  DirAcc={m['DirAcc']}%")

        path = f'models/lstm_{city_key}_pm2.5_h{h}.h5'
        model.save(path)

        rows.append({'Ville': city_name, 'Modele': 'LSTM', 'Horizon': f'H+{h}h', **m})

    return rows

# ============================================================================
# ARIMA — rolling forecast
# ============================================================================

def train_arima_city(city_name, city_key):
    from statsmodels.tsa.arima.model import ARIMA as _ARIMA

    print(f"\n  [ARIMA] {city_name}  ({ARIMA_SAMPLE} pts rolling)")
    train, test = load_data(city_key)

    series_train = train[POLLUTANT].dropna().values
    series_test  = test[POLLUTANT].dropna().values[:ARIMA_SAMPLE]
    history      = list(series_train[-600:])
    rows         = []

    for h in HORIZONS:
        print(f"    H+{h}h ...", end='', flush=True)
        preds = []
        hist  = list(history)

        for i in range(len(series_test) - h):
            try:
                fit = _ARIMA(hist, order=(1, 1, 1)).fit()
                preds.append(fit.forecast(steps=h)[-1])
            except Exception:
                preds.append(hist[-1])
            hist.append(series_test[i])
            if (i + 1) % 300 == 0:
                print(f" {i+1}", end='', flush=True)

        y_true = series_test[h:]
        y_pred = np.array(preds)
        n = min(len(y_true), len(y_pred))
        y_true, y_pred = y_true[:n], y_pred[:n]

        m = metrics(y_true, y_pred)
        print(f"  RMSE={m['RMSE']}  MAE={m['MAE']}  R2={m['R2']}  MAPE={m['MAPE']}%  DirAcc={m['DirAcc']}%")

        rows.append({'Ville': city_name, 'Modele': 'ARIMA', 'Horizon': f'H+{h}h', **m})

    return rows

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':

    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')

    print("=" * 65)
    print("  REENTRANEMENT COMPLET 2026")
    print("  XGBoost + LSTM + ARIMA — 3 villes — 3 horizons — PM2.5")
    print("=" * 65)

    all_rows = []

    # ---- XGBoost ----
    print("\n" + "=" * 65)
    print("  XGBOOST")
    print("=" * 65)
    try:
        import xgboost
        for name, key in CITIES.items():
            all_rows += train_xgboost_city(name, key)
    except ImportError:
        print("  xgboost non installe : pip install xgboost")

    # ---- LSTM ----
    print("\n" + "=" * 65)
    print("  LSTM")
    print("=" * 65)
    try:
        import tensorflow
        for name, key in CITIES.items():
            all_rows += train_lstm_city(name, key)
    except ImportError:
        print("  tensorflow non installe : pip install tensorflow")

    # ---- ARIMA ----
    print("\n" + "=" * 65)
    print("  ARIMA (rolling forecast)")
    print("=" * 65)
    try:
        import statsmodels
        for name, key in CITIES.items():
            all_rows += train_arima_city(name, key)
    except ImportError:
        print("  statsmodels non installe : pip install statsmodels")

    # ---- Tableau final ----
    df = pd.DataFrame(all_rows)

    order_v = {'Bruxelles': 0, 'Anvers': 1, 'Liege': 2}
    order_m = {'ARIMA': 0, 'XGBoost': 1, 'LSTM': 2}
    order_h = {'H+1h': 0, 'H+6h': 1, 'H+24h': 2}
    df['_v'] = df['Ville'].map(order_v)
    df['_m'] = df['Modele'].map(order_m)
    df['_h'] = df['Horizon'].map(order_h)
    df = df.sort_values(['_v', '_h', '_m']).drop(columns=['_v','_m','_h'])

    out = 'results/metrics_2026.csv'
    df.to_csv(out, index=False)

    print("\n\n" + "=" * 80)
    print("  TABLEAU FINAL — PM2.5 — Donnees 2026")
    print("=" * 80)
    print(f"\n{'Ville':<12} {'Modele':<10} {'Horizon':<9} {'RMSE':<8} {'MAE':<8} {'R2':<8} {'MAPE':<8} {'DirAcc'}")
    print("-" * 76)

    prev_v = ''
    for _, r in df.iterrows():
        if r['Ville'] != prev_v and prev_v != '':
            print()
        prev_v = r['Ville']
        print(f"{r['Ville']:<12} {r['Modele']:<10} {r['Horizon']:<9} "
              f"{r['RMSE']:<8} {r['MAE']:<8} {r['R2']:<8} "
              f"{r['MAPE']:<7}% {r['DirAcc']}%")

    print(f"\n  Sauvegarde : {out}")
    print("=" * 80)
