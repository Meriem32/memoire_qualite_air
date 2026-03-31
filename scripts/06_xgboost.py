"""
SCRIPT 6 : MODÈLE XGBOOST
Auteur : Assistant IA
Date : Février 2025
Description : Modèle XGBoost pour prédiction qualité de l'air
              - Gradient Boosting optimisé
              - Multi-horizon (1h, 6h, 24h)
              - Feature importance
              - Comparaison avec ARIMA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from datetime import datetime
import pickle

# XGBoost
try:
    import xgboost as xgb
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    print("  XGBoost not installed")
    print("Install with: pip install xgboost")
    XGBOOST_AVAILABLE = False

# Scikit-learn pour métriques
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

# Horizons de prédiction (en heures)
HORIZONS = [1, 6, 24]

# Paramètres XGBoost (optimisés pour time series)
XGBOOST_PARAMS = {
    'n_estimators': 100,          # Nombre d'arbres
    'max_depth': 6,               # Profondeur max des arbres
    'learning_rate': 0.1,         # Taux d'apprentissage
    'subsample': 0.8,             # Fraction d'échantillons par arbre
    'colsample_bytree': 0.8,      # Fraction de features par arbre
    'random_state': 42,           # Reproductibilité
    'n_jobs': -1                  # Utiliser tous les CPU
}

# ============================================================================
# CHARGEMENT DONNÉES
# ============================================================================

def load_train_test_data(city):
    """
    Charge les données train et test avec features
    """
    
    print(f"\n Chargement des données : {city}")
    print("="*50)
    
    train_file = f'data/features/{city.lower()}_train.csv'
    test_file = f'data/features/{city.lower()}_test.csv'
    
    if not os.path.exists(train_file) or not os.path.exists(test_file):
        print(f" Fichiers introuvables")
        print(f" Exécutez d'abord le Script 4 (feature engineering)")
        return None, None
    
    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)
    
    train['timestamp'] = pd.to_datetime(train['timestamp'])
    test['timestamp'] = pd.to_datetime(test['timestamp'])
    
    print(f"   Train : {len(train):,} lignes")
    print(f"      Période : {train['timestamp'].min()} → {train['timestamp'].max()}")
    
    print(f"   Test : {len(test):,} lignes")
    print(f"      Période : {test['timestamp'].min()} → {test['timestamp'].max()}")
    
    return train, test

def prepare_features(train, test, pollutant, horizon):
    """
    Prépare X (features) et y (target) pour un horizon donné
    """
    
    print(f"\n Préparation des features pour horizon {horizon}h...")
    
    # Colonnes à exclure
    exclude_cols = [
        'timestamp',                    # Pas une feature
        pollutant,                      # C'est la target
        'PM2.5', 'PM10', 'NO2', 'O3'   # Autres polluants (éviter data leakage)
    ]
    
    # Garder seulement les features utiles
    feature_cols = [col for col in train.columns if col not in exclude_cols]
    
    # Créer la target décalée (pour prédire horizon h en avance)
    y_train = train[pollutant].shift(-horizon).iloc[:-horizon]
    y_test = test[pollutant].shift(-horizon).iloc[:-horizon]
    
    # Features correspondantes
    X_train = train[feature_cols].iloc[:-horizon]
    X_test = test[feature_cols].iloc[:-horizon]
    
    print(f"    X_train : {X_train.shape}")
    print(f"    X_test : {X_test.shape}")
    print(f"    Nombre de features : {len(feature_cols)}")
    
    return X_train, X_test, y_train, y_test, feature_cols

# ============================================================================
# ENTRAÎNEMENT XGBOOST
# ============================================================================

def train_xgboost(X_train, y_train, X_test, y_test, horizon):
    """
    Entraîne un modèle XGBoost
    """
    
    print(f"\n Entraînement XGBoost (horizon {horizon}h)...")
    
    # Créer le modèle
    model = XGBRegressor(**XGBOOST_PARAMS)
    
    # Entraîner
    print(f"  Entraînement en cours...")
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    
    print(f" Modèle entraîné avec succès")
    
    # Prédictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    return model, y_train_pred, y_test_pred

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
    
    print(f"\n RÉSULTATS {dataset} - Horizon {horizon}h :")
    print(f"   RMSE : {rmse:.3f} µg/m³")
    print(f"   MAE  : {mae:.3f} µg/m³")
    print(f"   R²   : {r2:.4f}")

# ============================================================================
# VISUALISATIONS
# ============================================================================

def plot_predictions(y_true, y_pred, city, pollutant, horizon, dataset='Test'):
    """
    Graphique prédictions vs réalité
    """
    
    print(f"\n Création du graphique...")
    
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # Limiter pour lisibilité
    n_samples = min(500, len(y_true))
    
    # Graphique 1 : Série temporelle
    axes[0].plot(range(n_samples), y_true[:n_samples], 
                 label='Réel', linewidth=1.5, alpha=0.8, color='blue')
    axes[0].plot(range(n_samples), y_pred[:n_samples], 
                 label='Prédit', linewidth=1.5, alpha=0.8, color='red')
    axes[0].set_title(f'XGBoost - {pollutant} - {city} (Horizon {horizon}h) - {dataset}', 
                     fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Échantillon')
    axes[0].set_ylabel(f'{pollutant} (µg/m³)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Graphique 2 : Scatter plot
    axes[1].scatter(y_true, y_pred, alpha=0.3, s=20, color='steelblue')
    
    # Ligne y=x
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[1].plot([min_val, max_val], [min_val, max_val], 
                 'r--', linewidth=2, label='Prédiction parfaite')
    
    # R²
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
    
    filename = f'figures/{city.lower()}_xgboost_{pollutant.lower()}_h{horizon}_{dataset.lower()}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"  Sauvegardé : {filename}")
    plt.close()

def plot_feature_importance(model, feature_names, city, pollutant, horizon):
    """
    Graphique d'importance des features
    """
    
    print(f"\nFeature importance...")
    
    # Obtenir les importances
    importances = model.feature_importances_
    
    # Créer DataFrame
    feature_imp = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    # Top 20
    top_20 = feature_imp.head(20)
    
    # Graphique
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ax.barh(range(len(top_20)), top_20['importance'], color='steelblue')
    ax.set_yticks(range(len(top_20)))
    ax.set_yticklabels(top_20['feature'])
    ax.invert_yaxis()
    ax.set_xlabel('Importance')
    ax.set_title(f'Top 20 Features - {city} - {pollutant} (Horizon {horizon}h)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_xgboost_importance_h{horizon}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f" Sauvegardé : {filename}")
    plt.close()
    
    return feature_imp

# ============================================================================
# PIPELINE COMPLET
# ============================================================================

def run_xgboost_pipeline(city, pollutant):
    """
    Pipeline complet XGBoost
    """
    
    print("\n" + "="*70)
    print(f" XGBOOST - {city.upper()} - {pollutant}")
    print("="*70)
    
    # 1. Charger données
    train, test = load_train_test_data(city)
    
    if train is None or test is None:
        return None
    
    # Vérifier que le polluant existe
    if pollutant not in train.columns:
        print(f" Polluant '{pollutant}' introuvable")
        return None
    
    # 2. Pour chaque horizon
    results = {}
    
    for horizon in HORIZONS:
        
        print(f"\n{'='*70}")
        print(f" HORIZON {horizon}h")
        print(f"{'='*70}")
        
        # Préparer features
        X_train, X_test, y_train, y_test, feature_cols = prepare_features(
            train, test, pollutant, horizon
        )
        
        # Entraîner
        model, y_train_pred, y_test_pred = train_xgboost(
            X_train, y_train, X_test, y_test, horizon
        )
        
        # Métriques Train
        rmse_train, mae_train, r2_train = calculate_metrics(y_train, y_train_pred)
        print_metrics(rmse_train, mae_train, r2_train, horizon, 'Train')
        
        # Métriques Test
        rmse_test, mae_test, r2_test = calculate_metrics(y_test, y_test_pred)
        print_metrics(rmse_test, mae_test, r2_test, horizon, 'Test')
        
        # Graphiques
        plot_predictions(y_test, y_test_pred, city, pollutant, horizon, 'Test')
        
        # Feature importance
        feature_imp = plot_feature_importance(model, feature_cols, city, pollutant, horizon)
        
        # Sauvegarder le modèle
        os.makedirs('models', exist_ok=True)
        model_file = f'models/xgboost_{city.lower()}_{pollutant.lower()}_h{horizon}.pkl'
        
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)
        
        print(f"\n Modèle sauvegardé : {model_file}")
        
        # Stocker résultats
        results[f'h{horizon}'] = {
            'rmse_train': rmse_train,
            'mae_train': mae_train,
            'r2_train': r2_train,
            'rmse_test': rmse_test,
            'mae_test': mae_test,
            'r2_test': r2_test,
            'feature_importance': feature_imp,
            'model': model
        }
    
    # 3. Résumé final
    print(f"\n{'='*70}")
    print(f" RÉSUMÉ FINAL - XGBOOST - {city} - {pollutant}")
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
    results_file = f'results/results_xgboost_{city.lower()}_{pollutant.lower()}.csv'
    summary_df.to_csv(results_file, index=False)
    print(f"\n Résultats sauvegardés : {results_file}")
    
    return results

# ============================================================================
# COMPARAISON AVEC ARIMA
# ============================================================================

def compare_with_arima(city, pollutant):
    """
    Compare les résultats XGBoost vs ARIMA
    """
    
    print(f"\n{'='*70}")
    print(f"COMPARAISON XGBOOST vs ARIMA")
    print(f"{'='*70}\n")
    
    # Charger résultats ARIMA
    arima_file = f'results/results_arima_{city.lower()}_{pollutant.lower()}.csv'
    xgb_file = f'results/results_xgboost_{city.lower()}_{pollutant.lower()}.csv'
    
    if not os.path.exists(arima_file):
        print(f"⚠️  Résultats ARIMA introuvables")
        print(f"   Exécutez d'abord le Script 5")
        return
    
    arima_results = pd.read_csv(arima_file)
    xgb_results = pd.read_csv(xgb_file)
    
    # Comparer
    print("Modèle      | Horizon | RMSE    | MAE     | R²")
    print("-" * 55)
    
    for i, horizon in enumerate(['h1', 'h6', 'h24']):
        arima_rmse = arima_results.iloc[i]['RMSE']
        xgb_rmse = xgb_results.iloc[i]['RMSE_test']
        
        improvement = ((float(arima_rmse) - float(xgb_rmse)) / float(arima_rmse)) * 100
        
        print(f"ARIMA       | {horizon:7s} | {float(arima_rmse):7.3f} | -       | -")        
        print(f"XGBoost     | {horizon:7s} | {xgb_rmse:7.3f} | {xgb_results.iloc[i]['MAE_test']:7.3f} | {xgb_results.iloc[i]['R²_test']:7.4f}")
        print(f"Amélioration: {improvement:+.1f}%")
        print("-" * 55)

# ============================================================================
# EXÉCUTION
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + " " * 25)
    print("MODÈLE XGBOOST - GRADIENT BOOSTING")
    print("" * 25 + "\n")
    
    if not XGBOOST_AVAILABLE:
        print("="*70)
        print("  XGBOOST NON INSTALLÉ")
        print("="*70)
        print("\n Pour installer XGBoost :")
        print("   pip install xgboost")
        print("\n XGBoost est un algorithme puissant de gradient boosting")
        print("   Il devrait largement battre ARIMA !")
        print("="*70)
    else:
        # Exécuter XGBoost
        results = run_xgboost_pipeline(CITY, POLLUTANT)
        
        if results:
            # Comparer avec ARIMA
            compare_with_arima(CITY, POLLUTANT)
            
            print("\n" + "="*70)
            print(" XGBOOST TERMINÉ AVEC SUCCÈS !")
            print("="*70)
            print(f"\n XGBoost entraîné pour {CITY} - {POLLUTANT}")
            print(f" {len(HORIZONS)} horizons : {HORIZONS}")
            print("\n Prochaine étape : Script 7 - LSTM (Deep Learning)")
            print("   Le LSTM devrait être encore meilleur !\n")
        else:
            print("\n Erreur lors de l'exécution")
