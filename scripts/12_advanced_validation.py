"""
SCRIPT 12 : VALIDATION CROISÉE + MÉTRIQUES AVANCÉES
Auteur : Assistant IA
Date : Février 2025
Description : Validation robuste et métriques avancées
              - TimeSeriesSplit validation croisée
              - MAPE, Direction Accuracy
              - Intervalles de confiance
              - Analyse des erreurs
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import warnings
from datetime import datetime

# Scikit-learn
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings('ignore')

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

CITY = 'Bruxelles'
POLLUTANT = 'PM2.5'
HORIZONS = [1, 6, 24]

# ============================================================================
# MÉTRIQUES AVANCÉES
# ============================================================================

def calculate_mape(y_true, y_pred):
    """
    Mean Absolute Percentage Error
    """
    # Éviter division par zéro
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def calculate_direction_accuracy(y_true, y_pred):
    """
    Direction Accuracy - % de fois où le modèle prédit la bonne tendance
    """
    # Calculer les changements
    true_direction = np.diff(y_true) > 0
    pred_direction = np.diff(y_pred) > 0
    
    # Comparer les directions
    correct = (true_direction == pred_direction).sum()
    total = len(true_direction)
    
    return (correct / total) * 100

def calculate_confidence_interval(y_true, y_pred, confidence=0.95):
    """
    Calcule l'intervalle de confiance des erreurs
    """
    errors = y_true - y_pred
    
    mean_error = np.mean(errors)
    std_error = np.std(errors)
    
    # Intervalle de confiance
    z_score = 1.96 if confidence == 0.95 else 2.576  # 95% ou 99%
    
    margin = z_score * (std_error / np.sqrt(len(errors)))
    
    ci_lower = mean_error - margin
    ci_upper = mean_error + margin
    
    return mean_error, ci_lower, ci_upper, std_error

def calculate_all_metrics(y_true, y_pred):
    """
    Calcule toutes les métriques
    """
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = calculate_mape(y_true, y_pred)
    dir_acc = calculate_direction_accuracy(y_true, y_pred)
    
    mean_err, ci_low, ci_high, std_err = calculate_confidence_interval(y_true, y_pred)
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2,
        'MAPE': mape,
        'Direction_Accuracy': dir_acc,
        'Mean_Error': mean_err,
        'CI_Lower': ci_low,
        'CI_Upper': ci_high,
        'Std_Error': std_err
    }

# ============================================================================
# VALIDATION CROISÉE TEMPORELLE
# ============================================================================

def time_series_cross_validation(model, X, y, n_splits=5):
    """
    Validation croisée avec TimeSeriesSplit
    """
    
    print(f"\n🔄 Validation croisée temporelle ({n_splits} splits)...")
    
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
        print(f"\n   Fold {fold}/{n_splits}")
        
        X_train_fold = X.iloc[train_idx]
        y_train_fold = y.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_val_fold = y.iloc[val_idx]
        
        # Entraîner
        model.fit(X_train_fold, y_train_fold)
        
        # Prédire
        y_pred_fold = model.predict(X_val_fold)
        
        # Métriques
        metrics = calculate_all_metrics(y_val_fold.values, y_pred_fold)
        
        metrics['fold'] = fold
        metrics['train_size'] = len(train_idx)
        metrics['val_size'] = len(val_idx)
        
        fold_results.append(metrics)
        
        print(f"      RMSE: {metrics['RMSE']:.3f}, R²: {metrics['R²']:.4f}, MAPE: {metrics['MAPE']:.2f}%")
    
    # Convertir en DataFrame
    results_df = pd.DataFrame(fold_results)
    
    # Moyennes
    print(f"\n📊 Résultats moyens sur {n_splits} folds :")
    print(f"   RMSE  : {results_df['RMSE'].mean():.3f} ± {results_df['RMSE'].std():.3f}")
    print(f"   MAE   : {results_df['MAE'].mean():.3f} ± {results_df['MAE'].std():.3f}")
    print(f"   R²    : {results_df['R²'].mean():.4f} ± {results_df['R²'].std():.4f}")
    print(f"   MAPE  : {results_df['MAPE'].mean():.2f}% ± {results_df['MAPE'].std():.2f}%")
    print(f"   Dir.Acc: {results_df['Direction_Accuracy'].mean():.2f}%")
    
    return results_df

# ============================================================================
# ANALYSE DES ERREURS
# ============================================================================

def analyze_errors(y_true, y_pred, city, pollutant, horizon):
    """
    Analyse détaillée des erreurs de prédiction
    """
    
    print(f"\n🔍 Analyse des erreurs...")
    
    errors = y_true - y_pred
    abs_errors = np.abs(errors)
    pct_errors = (errors / y_true) * 100
    
    # Statistiques
    print(f"\n📊 Statistiques des erreurs :")
    print(f"   Erreur moyenne   : {np.mean(errors):.3f} µg/m³")
    print(f"   Erreur médiane   : {np.median(errors):.3f} µg/m³")
    print(f"   Écart-type       : {np.std(errors):.3f} µg/m³")
    print(f"   Erreur max (abs) : {np.max(abs_errors):.3f} µg/m³")
    
    # Percentiles
    print(f"\n📊 Percentiles des erreurs absolues :")
    for p in [50, 75, 90, 95, 99]:
        print(f"   P{p}  : {np.percentile(abs_errors, p):.3f} µg/m³")
    
    # Graphiques
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Distribution des erreurs
    axes[0, 0].hist(errors, bins=50, color='#667eea', alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=2, label='Erreur nulle')
    axes[0, 0].axvline(np.mean(errors), color='green', linestyle='--', linewidth=2, label=f'Moyenne ({np.mean(errors):.2f})')
    axes[0, 0].set_xlabel('Erreur (µg/m³)')
    axes[0, 0].set_ylabel('Fréquence')
    axes[0, 0].set_title('Distribution des Erreurs', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Erreurs vs valeurs réelles
    axes[0, 1].scatter(y_true, errors, alpha=0.3, s=10, color='#667eea')
    axes[0, 1].axhline(0, color='red', linestyle='--', linewidth=2)
    axes[0, 1].set_xlabel(f'{pollutant} Réel (µg/m³)')
    axes[0, 1].set_ylabel('Erreur (µg/m³)')
    axes[0, 1].set_title('Erreurs vs Valeurs Réelles', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Erreurs absolues au fil du temps
    axes[1, 0].plot(abs_errors[:500], alpha=0.7, color='#f093fb', linewidth=1)
    axes[1, 0].axhline(np.mean(abs_errors), color='red', linestyle='--', linewidth=2, label=f'Moyenne ({np.mean(abs_errors):.2f})')
    axes[1, 0].set_xlabel('Échantillon')
    axes[1, 0].set_ylabel('Erreur Absolue (µg/m³)')
    axes[1, 0].set_title('Erreurs Absolues au Fil du Temps (premiers 500)', fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Q-Q plot
    from scipy import stats
    stats.probplot(errors, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title('Q-Q Plot (Normalité des Erreurs)', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Analyse des Erreurs - {city} - {pollutant} (H{horizon}h)', 
                 fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_error_analysis_h{horizon}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n💾 Graphique sauvegardé : {filename}")
    plt.close()
    
    # Analyser sous-groupes
    analyze_error_subgroups(y_true, errors, city, pollutant, horizon)

def analyze_error_subgroups(y_true, errors, city, pollutant, horizon):
    """
    Analyse les erreurs par sous-groupes
    """
    
    print(f"\n📊 Analyse par sous-groupes...")
    
    # Définir les seuils OMS
    low_mask = y_true <= 10
    medium_mask = (y_true > 10) & (y_true <= 25)
    high_mask = y_true > 25
    
    subgroups = {
        'Faible (≤10)': errors[low_mask],
        'Moyen (10-25)': errors[medium_mask],
        'Élevé (>25)': errors[high_mask]
    }
    
    print(f"\n   Niveaux de pollution :")
    for name, group_errors in subgroups.items():
        if len(group_errors) > 0:
            mae = np.mean(np.abs(group_errors))
            print(f"      {name:15s} : MAE = {mae:.3f} µg/m³ (n={len(group_errors)})")

# ============================================================================
# INTERVALLES DE PRÉDICTION
# ============================================================================

def plot_prediction_intervals(y_true, y_pred, city, pollutant, horizon, n_samples=200):
    """
    Graphique avec intervalles de confiance
    """
    
    print(f"\n📊 Création graphique avec intervalles...")
    
    # Calculer intervalles
    errors = y_true - y_pred
    std_error = np.std(errors)
    
    # Intervalles à 95%
    upper_bound = y_pred + 1.96 * std_error
    lower_bound = y_pred - 1.96 * std_error
    
    # Limiter pour lisibilité
    y_true_plot = y_true[:n_samples]
    y_pred_plot = y_pred[:n_samples]
    upper_plot = upper_bound[:n_samples]
    lower_plot = lower_bound[:n_samples]
    
    fig, ax = plt.subplots(figsize=(15, 6))
    
    x = range(n_samples)
    
    # Valeurs réelles
    ax.plot(x, y_true_plot, label='Réel', color='black', linewidth=2, alpha=0.8)
    
    # Prédictions
    ax.plot(x, y_pred_plot, label='Prédit', color='#667eea', linewidth=2, alpha=0.8)
    
    # Intervalle de confiance
    ax.fill_between(x, lower_plot, upper_plot, alpha=0.2, color='#667eea', label='IC 95%')
    
    ax.set_xlabel('Échantillon')
    ax.set_ylabel(f'{pollutant} (µg/m³)')
    ax.set_title(f'Prédictions avec Intervalles de Confiance - {city} (H{horizon}h)', 
                fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_prediction_intervals_h{horizon}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

# ============================================================================
# PIPELINE COMPLET
# ============================================================================

def run_advanced_validation(city, pollutant):
    """
    Pipeline complet de validation avancée
    """
    
    print("\n" + "="*70)
    print(f"🔬 VALIDATION AVANCÉE - {city.upper()} - {pollutant}")
    print("="*70)
    
    all_results = []
    
    for horizon in HORIZONS:
        
        print(f"\n{'='*70}")
        print(f"📊 HORIZON {horizon}h")
        print(f"{'='*70}")
        
        # Charger modèle
        model_file = f'models/xgboost_{city.lower()}_{pollutant.lower()}_h{horizon}.pkl'
        
        if not os.path.exists(model_file):
            print(f"❌ Modèle introuvable : {model_file}")
            continue
        
        with open(model_file, 'rb') as f:
            model = pickle.load(f)
        
        print(f"✅ Modèle chargé")
        
        # Charger données
        test_file = f'data/features/{city.lower()}_test.csv'
        test = pd.read_csv(test_file)
        
        exclude_cols = ['timestamp', 'PM2.5', 'PM10', 'NO2', 'O3']
        feature_cols = [col for col in test.columns if col not in exclude_cols]
        
        X_test = test[feature_cols].iloc[:-horizon]
        y_test = test[pollutant].shift(-horizon).iloc[:-horizon]
        
        # Prédictions
        y_pred = model.predict(X_test)
        
        # Métriques complètes
        print(f"\n📊 Métriques complètes :")
        metrics = calculate_all_metrics(y_test.values, y_pred)
        
        for metric, value in metrics.items():
            if metric not in ['Mean_Error', 'CI_Lower', 'CI_Upper', 'Std_Error']:
                if metric == 'MAPE' or metric == 'Direction_Accuracy':
                    print(f"   {metric:20s} : {value:.2f}%")
                else:
                    print(f"   {metric:20s} : {value:.4f}")
        
        print(f"\n📊 Intervalle de confiance (95%) :")
        print(f"   Erreur moyenne : {metrics['Mean_Error']:.3f} µg/m³")
        print(f"   IC 95%         : [{metrics['CI_Lower']:.3f}, {metrics['CI_Upper']:.3f}]")
        
        # Validation croisée (seulement pour h1 pour gagner du temps)
        if horizon == 1:
            train_file = f'data/features/{city.lower()}_train.csv'
            train = pd.read_csv(train_file)
            
            X_train = train[feature_cols].iloc[:-horizon]
            y_train = train[pollutant].shift(-horizon).iloc[:-horizon]
            
            cv_results = time_series_cross_validation(model, X_train, y_train, n_splits=5)
            
            # Sauvegarder CV results
            os.makedirs('results', exist_ok=True)
            cv_file = f'results/cv_results_{city.lower()}_h{horizon}.csv'
            cv_results.to_csv(cv_file, index=False)
            print(f"\n💾 CV results sauvegardés : {cv_file}")
        
        # Analyse des erreurs
        analyze_errors(y_test.values, y_pred, city, pollutant, horizon)
        
        # Graphique avec intervalles
        plot_prediction_intervals(y_test.values, y_pred, city, pollutant, horizon)
        
        # Stocker résultats
        metrics['Horizon'] = f'h{horizon}'
        all_results.append(metrics)
    
    # Sauvegarder tous les résultats
    results_df = pd.DataFrame(all_results)
    
    os.makedirs('results', exist_ok=True)
    results_file = f'results/advanced_metrics_{city.lower()}_{pollutant.lower()}.csv'
    results_df.to_csv(results_file, index=False)
    
    print(f"\n{'='*70}")
    print(f"📊 RÉSUMÉ FINAL")
    print(f"{'='*70}\n")
    print(results_df[['Horizon', 'RMSE', 'MAE', 'R²', 'MAPE', 'Direction_Accuracy']].to_string(index=False))
    
    print(f"\n💾 Résultats sauvegardés : {results_file}")
    
    print("\n" + "="*70)
    print("✅ VALIDATION AVANCÉE TERMINÉE !")
    print("="*70)

# ============================================================================
# EXÉCUTION
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "🔬 " * 25)
    print("VALIDATION CROISÉE + MÉTRIQUES AVANCÉES")
    print("🔬 " * 25 + "\n")
    
    # Exécuter
    run_advanced_validation(CITY, POLLUTANT)
    
    print("\n💡 Métriques expliquées :")
    print("   MAPE              : Erreur en %  (plus bas = mieux)")
    print("   Direction Accuracy: % prédictions correctes montée/descente")
    print("   IC 95%            : Intervalle de confiance des erreurs")
    print("\n🎓 Utilisez ces résultats dans votre Chapitre 6 !\n")
