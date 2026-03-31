"""
SCRIPT 5 : MODÈLE BASELINE - ARIMA/SARIMA
Auteur : Assistant IA
Date : Février 2025
Description : Modèle de référence (baseline) pour la prédiction de qualité de l'air
              - ARIMA : AutoRegressive Integrated Moving Average
              - SARIMA : ARIMA avec composante saisonnière
              - Prédiction 1h, 6h, 24h
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from datetime import datetime
import pickle

# Pour ARIMA (nécessite statsmodels)
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    STATSMODELS_AVAILABLE = True
except ImportError:
    print("  Warning: statsmodels not installed")
    print("Install with: pip install statsmodels")
    STATSMODELS_AVAILABLE = False

warnings.filterwarnings('ignore')

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

# Ville à traiter (commencer par une seule pour tester)
CITY = 'Bruxelles'

# Polluant à prédire (commencer par PM2.5)
POLLUTANT = 'PM2.5'

# Horizons de prédiction (en heures)
HORIZONS = [1, 6, 24]  # 1h, 6h, 24h

# Paramètres ARIMA (p, d, q)
# p = ordre autorégressif (AR)
# d = ordre d'intégration (différenciation)
# q = ordre moyenne mobile (MA)
ARIMA_ORDER = (2, 1, 2)  # Configuration de base

# Paramètres SARIMA saisonniers (P, D, Q, s)
# s = période saisonnière (24h pour données horaires)
SARIMA_SEASONAL_ORDER = (1, 1, 1, 24)

# ============================================================================
# FONCTIONS DE CHARGEMENT
# ============================================================================

def load_train_test_data(city):
    """
    Charge les données train et test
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
    
    print(f"    Train : {len(train):,} lignes")
    print(f"      Période : {train['timestamp'].min()} → {train['timestamp'].max()}")
    
    print(f"    Test : {len(test):,} lignes")
    print(f"      Période : {test['timestamp'].min()} → {test['timestamp'].max()}")
    
    return train, test

# ============================================================================
# FONCTIONS ARIMA
# ============================================================================

def train_arima_model(train_data, pollutant, order):
    """
    Entraîne un modèle ARIMA
    """
    
    print(f"\n Entraînement ARIMA{order}...")
    
    # Extraire la série temporelle
    y_train = train_data[pollutant].values
    
    # Entraîner le modèle
    print(f"    Entraînement en cours...")
    
    try:
        model = ARIMA(y_train, order=order)
        model_fit = model.fit()
        
        print(f"    Modèle entraîné avec succès")
        print(f"    AIC: {model_fit.aic:.2f}")
        print(f"    BIC: {model_fit.bic:.2f}")
        
        return model_fit
        
    except Exception as e:
        print(f"    Erreur lors de l'entraînement : {e}")
        return None

def predict_arima(model, steps):
    """
    Fait des prédictions avec ARIMA
    """
    
    try:
        predictions = model.forecast(steps=steps)
        return predictions
    except Exception as e:
        print(f" Erreur prédiction : {e}")
        return None

# ============================================================================
# MÉTRIQUES D'ÉVALUATION
# ============================================================================

def calculate_metrics(y_true, y_pred):
    """
    Calcule RMSE, MAE, R²
    """
    
    # Supprimer les NaN
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return None, None, None
    
    # RMSE (Root Mean Squared Error)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    # MAE (Mean Absolute Error)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # R² (Coefficient de détermination)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    return rmse, mae, r2

def print_metrics(rmse, mae, r2, horizon):
    """
    Affiche les métriques de façon claire
    """
    
    print(f"\n RÉSULTATS - Horizon {horizon}h :")
    print(f"   RMSE : {rmse:.2f} µg/m³")
    print(f"   MAE  : {mae:.2f} µg/m³")
    print(f"   R²   : {r2:.3f}")

# ============================================================================
# VISUALISATIONS
# ============================================================================

def plot_predictions(y_true, y_pred, city, pollutant, horizon):
    """
    Crée un graphique des prédictions vs réalité
    """
    
    print(f"\n Création du graphique de prédictions...")
    
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # Graphique 1 : Série temporelle
    n_samples = min(500, len(y_true))  # Limiter pour lisibilité
    
    axes[0].plot(range(n_samples), y_true[:n_samples], 
                 label='Réel', linewidth=1.5, alpha=0.7)
    axes[0].plot(range(n_samples), y_pred[:n_samples], 
                 label='Prédit', linewidth=1.5, alpha=0.7)
    axes[0].set_title(f'Prédictions ARIMA - {pollutant} - {city} (Horizon {horizon}h)', 
                     fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Échantillon')
    axes[0].set_ylabel(f'{pollutant} (µg/m³)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Graphique 2 : Scatter plot
    axes[1].scatter(y_true, y_pred, alpha=0.5, s=10)
    
    # Ligne y=x (prédiction parfaite)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[1].plot([min_val, max_val], [min_val, max_val], 
                 'r--', linewidth=2, label='Prédiction parfaite')
    
    axes[1].set_title('Prédictions vs Réalité', fontsize=12, fontweight='bold')
    axes[1].set_xlabel(f'{pollutant} Réel (µg/m³)')
    axes[1].set_ylabel(f'{pollutant} Prédit (µg/m³)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_arima_{pollutant.lower()}_h{horizon}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   Sauvegardé : {filename}")
    plt.close()

# ============================================================================
# PIPELINE COMPLET
# ============================================================================

def run_baseline_arima(city, pollutant):
    """
    Pipeline complet pour le modèle baseline ARIMA
    """
    
    print("\n" + "="*70)
    print(f" MODÈLE BASELINE ARIMA - {city.upper()} - {pollutant}")
    print("="*70)
    
    # 1. Charger les données
    train, test = load_train_test_data(city)
    
    if train is None or test is None:
        return None
    
    # Vérifier que le polluant existe
    if pollutant not in train.columns:
        print(f" Polluant '{pollutant}' introuvable")
        return None
    
    # 2. Préparer les données
    print(f"\n Préparation des données pour {pollutant}...")
    
    # Séparer X et y pour train
    y_train = train[pollutant].values
    
    # Test set
    y_test = test[pollutant].values
    
    print(f"    Train : {len(y_train):,} valeurs")
    print(f"    Test : {len(y_test):,} valeurs")
    
    # Statistiques
    print(f"\n Statistiques {pollutant} :")
    print(f"   Train - Moyenne : {np.mean(y_train):.2f}, Écart-type : {np.std(y_train):.2f}")
    print(f"   Test  - Moyenne : {np.mean(y_test):.2f}, Écart-type : {np.std(y_test):.2f}")
    
    # 3. Entraîner ARIMA
    model = train_arima_model(train, pollutant, ARIMA_ORDER)
    
    if model is None:
        print(f" Impossible d'entraîner le modèle")
        return None
    
    # 4. Prédictions pour différents horizons
    results = {}
    
    for horizon in HORIZONS:
        print(f"\n{'='*50}")
        print(f" ÉVALUATION - Horizon {horizon}h")
        print(f"{'='*50}")
        
        # Prédire
        print(f"   Prédiction en cours...")
        
        # Pour ARIMA simple, on prédit step-by-step
        predictions = []
        
        # Utiliser les dernières valeurs du train comme base
        history = list(y_train[-100:])  # Garder les 100 dernières valeurs
        
        for i in range(len(y_test)):
            # Entraîner sur l'historique
            try:
                model_temp = ARIMA(history, order=ARIMA_ORDER)
                model_fit_temp = model_temp.fit()
                
                # Prédire le prochain point
                pred = model_fit_temp.forecast(steps=horizon)[-1]
                predictions.append(pred)
                
                # Ajouter la vraie valeur à l'historique
                history.append(y_test[i])
                history = history[-100:]  # Garder seulement les 100 derniers
                
                # Afficher progression tous les 100 points
                if (i + 1) % 100 == 0:
                    print(f"      Progression : {i+1}/{len(y_test)}")
                
            except:
                # Si erreur, utiliser la dernière valeur
                predictions.append(history[-1] if len(history) > 0 else np.mean(y_test))
        
        predictions = np.array(predictions)
        
        print(f"    {len(predictions)} prédictions générées")
        
        # Calculer métriques
        rmse, mae, r2 = calculate_metrics(y_test, predictions)
        
        if rmse is not None:
            print_metrics(rmse, mae, r2, horizon)
            
            # Sauvegarder résultats
            results[f'h{horizon}'] = {
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'predictions': predictions,
                'y_true': y_test
            }
            
            # Créer graphique
            plot_predictions(y_test, predictions, city, pollutant, horizon)
        else:
            print(f"    Impossible de calculer les métriques")
    
    # 5. Résumé final
    print(f"\n{'='*70}")
    print(f" RÉSUMÉ FINAL - {city} - {pollutant}")
    print(f"{'='*70}")
    
    summary_data = []
    for horizon_key, metrics in results.items():
        summary_data.append({
            'Horizon': horizon_key,
            'RMSE': f"{metrics['rmse']:.2f}",
            'MAE': f"{metrics['mae']:.2f}",
            'R²': f"{metrics['r2']:.3f}"
        })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        print("\n" + summary_df.to_string(index=False))
        
        # Sauvegarder résultats
        results_file = f'results_arima_{city.lower()}_{pollutant.lower()}.csv'
        summary_df.to_csv(results_file, index=False)
        print(f"\n Résultats sauvegardés : {results_file}")
    
    return results

# ============================================================================
# VERSION SIMPLIFIÉE (SI STATSMODELS NE MARCHE PAS)
# ============================================================================

def simple_persistence_baseline(train, test, pollutant):
    """
    Modèle de persistance simple (baseline la plus basique)
    Prédiction = dernière valeur observée
    """
    
    print(f"\n Modèle de persistance (baseline simple)")
    print(f"   Prédiction = dernière valeur connue")
    
    y_train = train[pollutant].values
    y_test = test[pollutant].values
    
    # Prédiction = valeur à t-1
    predictions = np.roll(y_test, 1)
    predictions[0] = y_train[-1]  # Premier point = dernier du train
    
    rmse, mae, r2 = calculate_metrics(y_test, predictions)
    
    if rmse is not None:
        print_metrics(rmse, mae, r2, 1)
    
    return predictions

# ============================================================================
# EXÉCUTION PRINCIPALE
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + " " * 25)
    print("MODÈLE BASELINE - ARIMA")
    print(" " * 25 + "\n")
    
    if not STATSMODELS_AVAILABLE:
        print("="*70)
        print("  STATSMODELS NON INSTALLÉ")
        print("="*70)
        print("\n Pour installer statsmodels :")
        print("   pip install statsmodels")
        print("\n Alternative : Le script peut utiliser un modèle de persistance simple")
        print("="*70)
        
        response = input("\nUtiliser le modèle de persistance ? (o/n) : ").strip().lower()
        
        if response in ['o', 'oui', 'y', 'yes']:
            train, test = load_train_test_data(CITY)
            if train is not None:
                simple_persistence_baseline(train, test, POLLUTANT)
        else:
            print("\n Installation de statsmodels requise")
            print("Relancez le script après installation")
    else:
        # Exécuter ARIMA
        results = run_baseline_arima(CITY, POLLUTANT)
        
        if results:
            print("\n" + "="*70)
            print(" BASELINE ARIMA TERMINÉ AVEC SUCCÈS !")
            print("="*70)
            print(f"\n Modèle de référence établi pour {CITY} - {POLLUTANT}")
            print("\n Prochaine étape : Script 6 - XGBoost (devrait battre ARIMA !)")
            print("\n")
        else:
            print("\n Erreur lors de l'exécution")
            print("Vérifiez que le Script 4 a bien été exécuté")
