"""
SCRIPT 11 : OPTIMISATION HYPERPARAMÈTRES
Auteur : Assistant IA
Date : Février 2025
Description : Optimisation des hyperparamètres pour XGBoost et LSTM
              - GridSearchCV pour XGBoost
              - RandomizedSearchCV pour exploration rapide
              - Sauvegarde des meilleurs paramètres
              - Comparaison avant/après optimisation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import warnings
from datetime import datetime

# XGBoost
from xgboost import XGBRegressor

# Scikit-learn
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, make_scorer

warnings.filterwarnings('ignore')

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

CITY = 'Bruxelles'
POLLUTANT = 'PM2.5'
HORIZON = 1  # Optimiser pour horizon 1h (le plus important)

# Grilles de paramètres
XGBOOST_PARAM_GRID_QUICK = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3],
    'subsample': [0.8, 1.0]
}

XGBOOST_PARAM_GRID_DETAILED = {
    'n_estimators': [50, 100, 150, 200, 250],
    'max_depth': [3, 4, 5, 6, 7, 8],
    'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'min_child_weight': [1, 3, 5],
    'gamma': [0, 0.1, 0.2]
}

XGBOOST_RANDOM_PARAM_DIST = {
    'n_estimators': [50, 100, 150, 200, 250, 300],
    'max_depth': [3, 4, 5, 6, 7, 8, 9, 10],
    'learning_rate': [0.01, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'min_child_weight': [1, 2, 3, 4, 5],
    'gamma': [0, 0.05, 0.1, 0.15, 0.2],
    'reg_alpha': [0, 0.01, 0.1, 1],
    'reg_lambda': [0, 0.01, 0.1, 1]
}

# ============================================================================
# CHARGEMENT DONNÉES
# ============================================================================

def load_train_data(city, pollutant, horizon):
    """
    Charge les données d'entraînement
    """
    
    print(f"\n📂 Chargement des données...")
    
    train_file = f'data/features/{city.lower()}_train.csv'
    
    if not os.path.exists(train_file):
        print(f"❌ Fichier introuvable : {train_file}")
        return None, None, None
    
    train = pd.read_csv(train_file)
    
    # Préparer features
    exclude_cols = ['timestamp', 'PM2.5', 'PM10', 'NO2', 'O3']
    feature_cols = [col for col in train.columns if col not in exclude_cols]
    
    X_train = train[feature_cols].iloc[:-horizon]
    y_train = train[pollutant].shift(-horizon).iloc[:-horizon]
    
    print(f"   ✅ X_train : {X_train.shape}")
    print(f"   ✅ y_train : {y_train.shape}")
    
    return X_train, y_train, feature_cols

# ============================================================================
# OPTIMISATION XGBOOST
# ============================================================================

def optimize_xgboost_grid(X_train, y_train, param_grid, cv_splits=3):
    """
    Optimisation par GridSearchCV
    """
    
    print(f"\n🔍 Optimisation XGBoost - GridSearchCV")
    print(f"   Paramètres à tester : {np.prod([len(v) for v in param_grid.values()]):,} combinaisons")
    print(f"   CV splits : {cv_splits}")
    
    # TimeSeriesSplit pour validation croisée temporelle
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    
    # Modèle de base
    base_model = XGBRegressor(random_state=42, n_jobs=-1)
    
    # GridSearchCV
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=tscv,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=2
    )
    
    print(f"\n⏳ Entraînement en cours...")
    start_time = datetime.now()
    
    grid_search.fit(X_train, y_train)
    
    duration = (datetime.now() - start_time).total_seconds() / 60
    
    print(f"\n✅ Optimisation terminée en {duration:.1f} minutes")
    print(f"\n🏆 Meilleurs paramètres :")
    for param, value in grid_search.best_params_.items():
        print(f"   {param}: {value}")
    
    print(f"\n📊 Meilleur score (MSE) : {-grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.cv_results_

def optimize_xgboost_random(X_train, y_train, param_dist, n_iter=50, cv_splits=3):
    """
    Optimisation par RandomizedSearchCV (plus rapide)
    """
    
    print(f"\n🎲 Optimisation XGBoost - RandomizedSearchCV")
    print(f"   Itérations : {n_iter}")
    print(f"   CV splits : {cv_splits}")
    
    # TimeSeriesSplit
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    
    # Modèle de base
    base_model = XGBRegressor(random_state=42, n_jobs=-1)
    
    # RandomizedSearchCV
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=tscv,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=2,
        random_state=42
    )
    
    print(f"\n⏳ Entraînement en cours...")
    start_time = datetime.now()
    
    random_search.fit(X_train, y_train)
    
    duration = (datetime.now() - start_time).total_seconds() / 60
    
    print(f"\n✅ Optimisation terminée en {duration:.1f} minutes")
    print(f"\n🏆 Meilleurs paramètres :")
    for param, value in random_search.best_params_.items():
        print(f"   {param}: {value}")
    
    print(f"\n📊 Meilleur score (MSE) : {-random_search.best_score_:.4f}")
    
    return random_search.best_estimator_, random_search.best_params_, random_search.cv_results_

# ============================================================================
# ÉVALUATION ET COMPARAISON
# ============================================================================

def compare_models(model_baseline, model_optimized, X_test, y_test, city, pollutant):
    """
    Compare modèle baseline vs optimisé
    """
    
    print(f"\n📊 Comparaison Baseline vs Optimisé")
    print("="*50)
    
    # Prédictions baseline
    y_pred_baseline = model_baseline.predict(X_test)
    rmse_baseline = np.sqrt(mean_squared_error(y_test, y_pred_baseline))
    mae_baseline = mean_absolute_error(y_test, y_pred_baseline)
    r2_baseline = r2_score(y_test, y_pred_baseline)
    
    # Prédictions optimisé
    y_pred_optimized = model_optimized.predict(X_test)
    rmse_optimized = np.sqrt(mean_squared_error(y_test, y_pred_optimized))
    mae_optimized = mean_absolute_error(y_test, y_pred_optimized)
    r2_optimized = r2_score(y_test, y_pred_optimized)
    
    # Amélioration
    rmse_improvement = ((rmse_baseline - rmse_optimized) / rmse_baseline) * 100
    mae_improvement = ((mae_baseline - mae_optimized) / mae_baseline) * 100
    r2_improvement = ((r2_optimized - r2_baseline) / r2_baseline) * 100
    
    # Affichage
    print(f"\nBaseline :")
    print(f"   RMSE : {rmse_baseline:.3f}")
    print(f"   MAE  : {mae_baseline:.3f}")
    print(f"   R²   : {r2_baseline:.4f}")
    
    print(f"\nOptimisé :")
    print(f"   RMSE : {rmse_optimized:.3f}")
    print(f"   MAE  : {mae_optimized:.3f}")
    print(f"   R²   : {r2_optimized:.4f}")
    
    print(f"\nAmélioration :")
    print(f"   RMSE : {rmse_improvement:+.2f}%")
    print(f"   MAE  : {mae_improvement:+.2f}%")
    print(f"   R²   : {r2_improvement:+.2f}%")
    
    # Créer graphique
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Graphique 1 : Barres de comparaison
    metrics = ['RMSE', 'MAE', 'R²']
    baseline_values = [rmse_baseline, mae_baseline, r2_baseline]
    optimized_values = [rmse_optimized, mae_optimized, r2_optimized]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    axes[0].bar(x - width/2, baseline_values, width, label='Baseline', color='#667eea')
    axes[0].bar(x + width/2, optimized_values, width, label='Optimisé', color='#f093fb')
    
    axes[0].set_xlabel('Métrique')
    axes[0].set_ylabel('Valeur')
    axes[0].set_title('Comparaison Baseline vs Optimisé', fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Graphique 2 : Prédictions
    n_samples = min(300, len(y_test))
    
    axes[1].plot(range(n_samples), y_test[:n_samples], 
                 label='Réel', alpha=0.7, linewidth=1.5, color='black')
    axes[1].plot(range(n_samples), y_pred_baseline[:n_samples], 
                 label='Baseline', alpha=0.7, linewidth=1.5, color='#667eea')
    axes[1].plot(range(n_samples), y_pred_optimized[:n_samples], 
                 label='Optimisé', alpha=0.7, linewidth=1.5, color='#f093fb')
    
    axes[1].set_xlabel('Échantillon')
    axes[1].set_ylabel(f'{pollutant} (µg/m³)')
    axes[1].set_title('Prédictions Baseline vs Optimisé', fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_optimization_comparison.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n💾 Graphique sauvegardé : {filename}")
    plt.close()
    
    return {
        'baseline': {'rmse': rmse_baseline, 'mae': mae_baseline, 'r2': r2_baseline},
        'optimized': {'rmse': rmse_optimized, 'mae': mae_optimized, 'r2': r2_optimized},
        'improvement': {'rmse': rmse_improvement, 'mae': mae_improvement, 'r2': r2_improvement}
    }

def plot_cv_results(cv_results, city):
    """
    Visualise les résultats de validation croisée
    """
    
    print(f"\n📊 Visualisation des résultats CV...")
    
    results_df = pd.DataFrame(cv_results)
    
    # Top 10 meilleurs
    results_df = results_df.sort_values('rank_test_score').head(10)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.barh(range(len(results_df)), -results_df['mean_test_score'], color='#667eea')
    ax.set_yticks(range(len(results_df)))
    ax.set_yticklabels([f"Config {i+1}" for i in range(len(results_df))])
    ax.set_xlabel('MSE (plus bas = meilleur)')
    ax.set_title('Top 10 Configurations - GridSearch', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    ax.invert_yaxis()
    
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_cv_results.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

# ============================================================================
# PIPELINE COMPLET
# ============================================================================

def run_optimization(city, pollutant, mode='quick'):
    """
    Pipeline complet d'optimisation
    
    mode: 'quick' (GridSearch rapide), 'detailed' (GridSearch détaillé), 'random' (RandomSearch)
    """
    
    print("\n" + "="*70)
    print(f"⚙️  OPTIMISATION HYPERPARAMÈTRES - {city.upper()} - {pollutant}")
    print("="*70)
    
    # Charger données
    X_train, y_train, feature_cols = load_train_data(city, pollutant, HORIZON)
    
    if X_train is None:
        return
    
    # Charger données test pour comparaison
    test_file = f'data/features/{city.lower()}_test.csv'
    test = pd.read_csv(test_file)
    
    exclude_cols = ['timestamp', 'PM2.5', 'PM10', 'NO2', 'O3']
    feature_cols_test = [col for col in test.columns if col not in exclude_cols]
    
    X_test = test[feature_cols_test].iloc[:-HORIZON]
    y_test = test[pollutant].shift(-HORIZON).iloc[:-HORIZON]
    
    # Charger modèle baseline
    baseline_file = f'models/xgboost_{city.lower()}_{pollutant.lower()}_h{HORIZON}.pkl'
    
    if os.path.exists(baseline_file):
        with open(baseline_file, 'rb') as f:
            model_baseline = pickle.load(f)
        print(f"\n✅ Modèle baseline chargé")
    else:
        print(f"\n⚠️  Modèle baseline introuvable, création d'un modèle par défaut")
        model_baseline = XGBRegressor(random_state=42, n_jobs=-1)
        model_baseline.fit(X_train, y_train)
    
    # Optimisation
    if mode == 'quick':
        print(f"\n🚀 Mode : GridSearch RAPIDE (~5-10 min)")
        best_model, best_params, cv_results = optimize_xgboost_grid(
            X_train, y_train, XGBOOST_PARAM_GRID_QUICK, cv_splits=3
        )
    
    elif mode == 'detailed':
        print(f"\n🔍 Mode : GridSearch DÉTAILLÉ (~30-60 min)")
        best_model, best_params, cv_results = optimize_xgboost_grid(
            X_train, y_train, XGBOOST_PARAM_GRID_DETAILED, cv_splits=3
        )
    
    elif mode == 'random':
        print(f"\n🎲 Mode : RandomSearch (~10-15 min)")
        best_model, best_params, cv_results = optimize_xgboost_random(
            X_train, y_train, XGBOOST_RANDOM_PARAM_DIST, n_iter=50, cv_splits=3
        )
    
    # Comparer avec baseline
    comparison = compare_models(model_baseline, best_model, X_test, y_test, city, pollutant)
    
    # Visualiser CV results
    plot_cv_results(cv_results, city)
    
    # Sauvegarder meilleur modèle
    os.makedirs('models', exist_ok=True)
    optimized_file = f'models/xgboost_{city.lower()}_{pollutant.lower()}_h{HORIZON}_optimized.pkl'
    
    with open(optimized_file, 'wb') as f:
        pickle.dump(best_model, f)
    
    print(f"\n💾 Modèle optimisé sauvegardé : {optimized_file}")
    
    # Sauvegarder paramètres
    os.makedirs('results', exist_ok=True)
    params_file = f'results/best_params_{city.lower()}_h{HORIZON}.txt'
    
    with open(params_file, 'w') as f:
        f.write(f"MEILLEURS HYPERPARAMÈTRES - {city} - {pollutant} (H{HORIZON}h)\n")
        f.write("="*70 + "\n\n")
        for param, value in best_params.items():
            f.write(f"{param}: {value}\n")
        f.write("\n" + "="*70 + "\n")
        f.write("AMÉLIORATION vs BASELINE\n")
        f.write("="*70 + "\n\n")
        f.write(f"RMSE : {comparison['improvement']['rmse']:+.2f}%\n")
        f.write(f"MAE  : {comparison['improvement']['mae']:+.2f}%\n")
        f.write(f"R²   : {comparison['improvement']['r2']:+.2f}%\n")
    
    print(f"💾 Paramètres sauvegardés : {params_file}")
    
    print("\n" + "="*70)
    print("✅ OPTIMISATION TERMINÉE !")
    print("="*70)

# ============================================================================
# EXÉCUTION
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "⚙️  " * 25)
    print("OPTIMISATION HYPERPARAMÈTRES")
    print("⚙️  " * 25 + "\n")
    
    print("Choisissez le mode d'optimisation :")
    print("1. Quick (GridSearch rapide, ~5-10 min)")
    print("2. Detailed (GridSearch complet, ~30-60 min)")
    print("3. Random (RandomSearch, ~10-15 min)")
    
    choice = input("\nVotre choix (1/2/3) : ").strip()
    
    if choice == '1':
        mode = 'quick'
    elif choice == '2':
        mode = 'detailed'
    elif choice == '3':
        mode = 'random'
    else:
        print("❌ Choix invalide, utilisation du mode 'quick'")
        mode = 'quick'
    
    # Exécuter
    run_optimization(CITY, POLLUTANT, mode=mode)
    
    print("\n💡 Conseil : Utilisez le modèle optimisé pour de meilleures prédictions !")
    print("   Le fichier se termine par '_optimized.pkl'\n")
