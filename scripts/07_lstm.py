"""
SCRIPT 7 : MODÈLE LSTM (DEEP LEARNING)
Auteur : Assistant IA
Date : Février 2025
Description : Réseau de neurones LSTM pour prédiction qualité de l'air
              - Long Short-Term Memory
              - Architecture optimisée pour séries temporelles
              - Multi-horizon (1h, 6h, 24h)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from datetime import datetime
import pickle

# TensorFlow/Keras pour LSTM
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    TENSORFLOW_AVAILABLE = True
except ImportError:
    print("⚠️  TensorFlow not installed")
    print("Install with: pip install tensorflow")
    TENSORFLOW_AVAILABLE = False

# Scikit-learn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

# Ville à traiter
CITY = 'Bruxelles'

# Polluant à prédire
POLLUTANT = 'PM2.5'

# Horizons de prédiction
HORIZONS = [1, 6, 24]

# Paramètres LSTM
LSTM_PARAMS = {
    'sequence_length': 24,     # Utiliser les 24 dernières heures
    'lstm_units': 50,          # Nombre de neurones LSTM
    'dropout': 0.2,            # Dropout pour éviter overfitting
    'epochs': 50,              # Nombre d'epochs
    'batch_size': 32,          # Taille des batches
    'validation_split': 0.1    # 10% pour validation
}

# ============================================================================
# CHARGEMENT DONNÉES
# ============================================================================

def load_train_test_data(city):
    """
    Charge les données train et test
    """
    
    print(f"\n📂 Chargement des données : {city}")
    print("="*50)
    
    train_file = f'data/features/{city.lower()}_train.csv'
    test_file = f'data/features/{city.lower()}_test.csv'
    
    if not os.path.exists(train_file) or not os.path.exists(test_file):
        print(f"❌ Fichiers introuvables")
        return None, None
    
    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)
    
    train['timestamp'] = pd.to_datetime(train['timestamp'])
    test['timestamp'] = pd.to_datetime(test['timestamp'])
    
    print(f"   ✅ Train : {len(train):,} lignes")
    print(f"   ✅ Test : {len(test):,} lignes")
    
    return train, test

# ============================================================================
# PRÉPARATION DONNÉES POUR LSTM
# ============================================================================

def prepare_sequences(data, target_col, sequence_length):
    """
    Crée des séquences pour LSTM
    
    LSTM nécessite des séquences :
    Input : [t-24, t-23, ..., t-1] (24 heures passées)
    Output : [t+h] (valeur à prédire)
    """
    
    sequences = []
    targets = []
    
    for i in range(sequence_length, len(data)):
        # Séquence des 24 dernières heures
        seq = data[i-sequence_length:i]
        sequences.append(seq)
        
        # Cible à prédire
        targets.append(data[i, target_col])
    
    return np.array(sequences), np.array(targets)

def prepare_lstm_data(train, test, pollutant, horizon, sequence_length=24):
    """
    Prépare les données au format LSTM
    """
    
    print(f"\n🔧 Préparation des données LSTM (horizon {horizon}h)...")
    
    # Colonnes à exclure
    exclude_cols = [
        'timestamp',
        'PM2.5', 'PM10', 'NO2', 'O3'  # Polluants
    ]
    
    # Features
    feature_cols = [col for col in train.columns if col not in exclude_cols]
    
    # Extraire features et target
    X_train_flat = train[feature_cols].values
    X_test_flat = test[feature_cols].values
    
    y_train = train[pollutant].values
    y_test = test[pollutant].values
    
    # Décaler la target pour prédire h heures en avance
    y_train = y_train[horizon:]
    y_test = y_test[horizon:]
    
    X_train_flat = X_train_flat[:-horizon]
    X_test_flat = X_test_flat[:-horizon]
    
    # Normalisation (IMPORTANT pour LSTM)
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train_flat)
    X_test_scaled = scaler_X.transform(X_test_flat)
    
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()
    
    # Créer séquences
    X_train_seq, y_train_seq = prepare_sequences(
        X_train_scaled, 
        target_col=-1,  # Dernière colonne (sera ignorée, on utilise y_train_scaled)
        sequence_length=sequence_length
    )
    
    X_test_seq, y_test_seq = prepare_sequences(
        X_test_scaled,
        target_col=-1,
        sequence_length=sequence_length
    )
    
    # Ajuster y (car prepare_sequences prend aussi des éléments de y)
    y_train_final = y_train_scaled[sequence_length:]
    y_test_final = y_test_scaled[sequence_length:]
    
    print(f"   ✅ X_train : {X_train_seq.shape}")
    print(f"   ✅ X_test : {X_test_seq.shape}")
    print(f"   ✅ Sequence length : {sequence_length}h")
    print(f"   ✅ Features : {X_train_seq.shape[2]}")
    
    return X_train_seq, X_test_seq, y_train_final, y_test_final, scaler_y, len(feature_cols)

# ============================================================================
# MODÈLE LSTM
# ============================================================================

def build_lstm_model(input_shape, lstm_units=50, dropout=0.2):
    """
    Construit l'architecture LSTM
    """
    
    model = Sequential([
        # Première couche LSTM
        LSTM(lstm_units, return_sequences=True, input_shape=input_shape),
        Dropout(dropout),
        
        # Deuxième couche LSTM
        LSTM(lstm_units // 2, return_sequences=False),
        Dropout(dropout),
        
        # Couches Dense
        Dense(25, activation='relu'),
        Dense(1)  # Sortie : une seule valeur (prédiction)
    ])
    
    # Compiler
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    return model

def train_lstm(X_train, y_train, X_test, y_test, city, pollutant, horizon):
    """
    Entraîne le modèle LSTM
    """
    
    print(f"\n🤖 Entraînement LSTM (horizon {horizon}h)...")
    
    # Construire le modèle
    input_shape = (X_train.shape[1], X_train.shape[2])
    
    model = build_lstm_model(
        input_shape,
        lstm_units=LSTM_PARAMS['lstm_units'],
        dropout=LSTM_PARAMS['dropout']
    )
    
    print(f"\n📊 Architecture du modèle :")
    model.summary()
    
    # Callbacks
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    # Entraîner
    print(f"\n⏳ Entraînement en cours...")
    
    history = model.fit(
        X_train, y_train,
        epochs=LSTM_PARAMS['epochs'],
        batch_size=LSTM_PARAMS['batch_size'],
        validation_split=LSTM_PARAMS['validation_split'],
        callbacks=[early_stop],
        verbose=1
    )
    
    print(f"\n✅ Modèle entraîné avec succès")
    
    # Prédictions
    y_train_pred = model.predict(X_train).flatten()
    y_test_pred = model.predict(X_test).flatten()
    
    return model, y_train_pred, y_test_pred, history

# ============================================================================
# MÉTRIQUES
# ============================================================================

def calculate_metrics(y_true, y_pred):
    """
    Calcule RMSE, MAE, R²
    """
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    return rmse, mae, r2

def print_metrics(rmse, mae, r2, horizon, dataset='Test'):
    """
    Affiche les métriques
    """
    
    print(f"\n📊 RÉSULTATS {dataset} - Horizon {horizon}h :")
    print(f"   RMSE : {rmse:.3f} µg/m³")
    print(f"   MAE  : {mae:.3f} µg/m³")
    print(f"   R²   : {r2:.4f}")

# ============================================================================
# VISUALISATIONS
# ============================================================================

def plot_predictions(y_true, y_pred, city, pollutant, horizon):
    """
    Graphique prédictions vs réalité
    """
    
    print(f"\n📊 Création du graphique...")
    
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    n_samples = min(500, len(y_true))
    
    # Série temporelle
    axes[0].plot(range(n_samples), y_true[:n_samples], 
                 label='Réel', linewidth=1.5, alpha=0.8, color='blue')
    axes[0].plot(range(n_samples), y_pred[:n_samples], 
                 label='Prédit', linewidth=1.5, alpha=0.8, color='red')
    axes[0].set_title(f'LSTM - {pollutant} - {city} (Horizon {horizon}h)', 
                     fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Échantillon')
    axes[0].set_ylabel(f'{pollutant} (µg/m³)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Scatter plot
    axes[1].scatter(y_true, y_pred, alpha=0.3, s=20, color='steelblue')
    
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[1].plot([min_val, max_val], [min_val, max_val], 
                 'r--', linewidth=2, label='Prédiction parfaite')
    
    r2 = r2_score(y_true, y_pred)
    axes[1].text(0.05, 0.95, f'R² = {r2:.4f}', 
                transform=axes[1].transAxes, fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    axes[1].set_title('Prédictions vs Réalité', fontsize=12, fontweight='bold')
    axes[1].set_xlabel(f'{pollutant} Réel (µg/m³)')
    axes[1].set_ylabel(f'{pollutant} Prédit (µg/m³)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_lstm_{pollutant.lower()}_h{horizon}_test.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

def plot_training_history(history, city, pollutant, horizon):
    """
    Graphique de l'historique d'entraînement
    """
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Train Loss')
    axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_title('Évolution de la Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(history.history['mae'], label='Train MAE')
    axes[1].plot(history.history['val_mae'], label='Validation MAE')
    axes[1].set_title('Évolution du MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_lstm_training_h{horizon}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

# ============================================================================
# PIPELINE COMPLET
# ============================================================================

def run_lstm_pipeline(city, pollutant):
    """
    Pipeline complet LSTM
    """
    
    print("\n" + "="*70)
    print(f"🧠 LSTM - {city.upper()} - {pollutant}")
    print("="*70)
    
    # Charger données
    train, test = load_train_test_data(city)
    
    if train is None or test is None:
        return None
    
    # Vérifier polluant
    if pollutant not in train.columns:
        print(f"❌ Polluant '{pollutant}' introuvable")
        return None
    
    # Pour chaque horizon
    results = {}
    
    for horizon in HORIZONS:
        
        print(f"\n{'='*70}")
        print(f"🎯 HORIZON {horizon}h")
        print(f"{'='*70}")
        
        # Préparer données
        X_train, X_test, y_train, y_test, scaler_y, n_features = prepare_lstm_data(
            train, test, pollutant, horizon, 
            LSTM_PARAMS['sequence_length']
        )
        
        # Entraîner
        model, y_train_pred, y_test_pred, history = train_lstm(
            X_train, y_train, X_test, y_test, city, pollutant, horizon
        )
        
        # Dénormaliser les prédictions
        y_train_real = scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
        y_test_real = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
        y_train_pred_real = scaler_y.inverse_transform(y_train_pred.reshape(-1, 1)).flatten()
        y_test_pred_real = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()
        
        # Métriques
        rmse_train, mae_train, r2_train = calculate_metrics(y_train_real, y_train_pred_real)
        print_metrics(rmse_train, mae_train, r2_train, horizon, 'Train')
        
        rmse_test, mae_test, r2_test = calculate_metrics(y_test_real, y_test_pred_real)
        print_metrics(rmse_test, mae_test, r2_test, horizon, 'Test')
        
        # Graphiques
        plot_predictions(y_test_real, y_test_pred_real, city, pollutant, horizon)
        plot_training_history(history, city, pollutant, horizon)
        
        # Sauvegarder modèle
        os.makedirs('models', exist_ok=True)
        model_file = f'models/lstm_{city.lower()}_{pollutant.lower()}_h{horizon}.h5'
        model.save(model_file)
        print(f"\n💾 Modèle sauvegardé : {model_file}")
        
        # Stocker résultats
        results[f'h{horizon}'] = {
            'rmse_train': rmse_train,
            'mae_train': mae_train,
            'r2_train': r2_train,
            'rmse_test': rmse_test,
            'mae_test': mae_test,
            'r2_test': r2_test,
            'model': model
        }
    
    # Résumé final
    print(f"\n{'='*70}")
    print(f"📊 RÉSUMÉ FINAL - LSTM - {city} - {pollutant}")
    print(f"{'='*70}\n")
    
    summary_data = []
    for horizon_key, metrics in results.items():
        summary_data.append({
            'Horizon': horizon_key,
            'RMSE_train': f"{metrics['rmse_train']:.3f}",
            'RMSE_test': f"{metrics['rmse_test']:.3f}",
            'MAE_test': f"{metrics['mae_test']:.3f}",
            'R²_test': f"{metrics['r2_test']:.4f}"
        })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    
    # Sauvegarder résultats
    os.makedirs('results', exist_ok=True)
    results_file = f'results/results_lstm_{city.lower()}_{pollutant.lower()}.csv'
    summary_df.to_csv(results_file, index=False)
    print(f"\n💾 Résultats sauvegardés : {results_file}")
    
    return results

# ============================================================================
# EXÉCUTION
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "🧠 " * 25)
    print("MODÈLE LSTM - DEEP LEARNING")
    print("🧠 " * 25 + "\n")
    
    if not TENSORFLOW_AVAILABLE:
        print("="*70)
        print("⚠️  TENSORFLOW NON INSTALLÉ")
        print("="*70)
        print("\n📦 Pour installer TensorFlow :")
        print("   pip install tensorflow")
        print("\n💡 TensorFlow permet d'utiliser des réseaux de neurones")
        print("   LSTM = spécialisé pour séries temporelles")
        print("="*70)
    else:
        # Désactiver warnings TensorFlow
        tf.get_logger().setLevel('ERROR')
        
        # Exécuter LSTM
        results = run_lstm_pipeline(CITY, POLLUTANT)
        
        if results:
            print("\n" + "="*70)
            print("✅ LSTM TERMINÉ AVEC SUCCÈS !")
            print("="*70)
            print(f"\n🧠 LSTM entraîné pour {CITY} - {POLLUTANT}")
            print(f"📊 {len(HORIZONS)} horizons : {HORIZONS}")
            print("\n💡 Prochaine étape : Comparaison ARIMA vs XGBoost vs LSTM")
            print("   Voir quel modèle performe le mieux !\n")
        else:
            print("\n❌ Erreur lors de l'exécution")
