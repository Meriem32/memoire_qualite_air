"""
SCRIPT 10 : SHAP EXPLAINABILITY
Auteur : Assistant IA
Date : Février 2025
Description : Analyse d'explainability avec SHAP
              - SHAP values pour XGBoost
              - Feature importance globale
              - Feature importance locale (exemples)
              - Visualisations SHAP
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import warnings

# SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    print("⚠️  SHAP not installed")
    print("Install with: pip install shap")
    SHAP_AVAILABLE = False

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
# CHARGEMENT
# ============================================================================

def load_model_and_data(city, pollutant, horizon):
    """
    Charge le modèle XGBoost et les données de test
    """
    
    print(f"\n📂 Chargement modèle et données (horizon {horizon}h)...")
    
    # Charger modèle
    model_file = f'models/xgboost_{city.lower()}_{pollutant.lower()}_h{horizon}.pkl'
    
    if not os.path.exists(model_file):
        print(f"❌ Modèle introuvable : {model_file}")
        return None, None, None
    
    with open(model_file, 'rb') as f:
        model = pickle.load(f)
    
    print(f"   ✅ Modèle chargé")
    
    # Charger données test
    test_file = f'data/features/{city.lower()}_test.csv'
    
    if not os.path.exists(test_file):
        print(f"❌ Données introuvables")
        return None, None, None
    
    test = pd.read_csv(test_file)
    
    # Préparer features
    exclude_cols = ['timestamp', 'PM2.5', 'PM10', 'NO2', 'O3']
    feature_cols = [col for col in test.columns if col not in exclude_cols]
    
    X_test = test[feature_cols].iloc[:-horizon]
    y_test = test[pollutant].shift(-horizon).iloc[:-horizon]
    
    print(f"   ✅ Données test : {X_test.shape}")
    
    return model, X_test, feature_cols

# ============================================================================
# SHAP ANALYSIS
# ============================================================================

def compute_shap_values(model, X_test, sample_size=1000):
    """
    Calcule les SHAP values
    """
    
    print(f"\n🔍 Calcul des SHAP values...")
    print(f"   Échantillon : {sample_size} observations")
    
    # Sous-échantillonner pour vitesse
    if len(X_test) > sample_size:
        X_sample = X_test.sample(n=sample_size, random_state=42)
    else:
        X_sample = X_test
    
    # Créer explainer
    print(f"   ⏳ Création de l'explainer SHAP...")
    
    # Fix pour compatibilité XGBoost + SHAP
    try:
        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    except:
        # Fallback si erreur
        try:
            explainer = shap.TreeExplainer(model, model_output="raw")
        except:
            print(f"   ⚠️  Erreur création explainer, utilisation méthode alternative...")
            explainer = shap.Explainer(model, X_sample)
    
    # Calculer SHAP values
    print(f"   ⏳ Calcul des SHAP values (peut prendre 1-2 min)...")
    shap_values = explainer.shap_values(X_sample)
    
    print(f"   ✅ SHAP values calculées : {shap_values.shape}")
    
    return explainer, shap_values, X_sample

# ============================================================================
# VISUALISATIONS SHAP
# ============================================================================

def plot_shap_summary(shap_values, X_sample, city, pollutant, horizon):
    """
    Summary plot - importance globale
    """
    
    print(f"\n📊 Création du summary plot...")
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
    plt.title(f'SHAP Summary Plot - {city} - {pollutant} (Horizon {horizon}h)', 
             fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_shap_summary_h{horizon}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

def plot_shap_bar(shap_values, X_sample, city, pollutant, horizon):
    """
    Bar plot - top features par importance moyenne absolue
    """
    
    print(f"\n📊 Création du bar plot...")
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, max_display=20)
    plt.title(f'Top 20 Features par Importance - {city} (Horizon {horizon}h)', 
             fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_shap_bar_h{horizon}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

def plot_shap_waterfall(explainer, shap_values, X_sample, city, pollutant, horizon, idx=0):
    """
    Waterfall plot - explication d'une prédiction individuelle
    """
    
    print(f"\n📊 Création du waterfall plot (exemple {idx})...")
    
    plt.figure(figsize=(10, 8))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value,
            data=X_sample.iloc[idx],
            feature_names=X_sample.columns.tolist()
        ),
        show=False,
        max_display=15
    )
    plt.title(f'Explication Prédiction Individuelle - {city} (Horizon {horizon}h)', 
             fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    filename = f'figures/{city.lower()}_shap_waterfall_h{horizon}_ex{idx}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

def plot_shap_dependence(shap_values, X_sample, feature, city, pollutant, horizon):
    """
    Dependence plot - relation entre une feature et SHAP value
    """
    
    print(f"\n📊 Création du dependence plot pour '{feature}'...")
    
    plt.figure(figsize=(10, 6))
    shap.dependence_plot(
        feature, 
        shap_values, 
        X_sample, 
        show=False
    )
    plt.title(f'SHAP Dependence Plot - {feature} - {city} (H{horizon}h)', 
             fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    feature_safe = feature.replace('/', '_').replace(' ', '_')
    filename = f'figures/{city.lower()}_shap_dep_{feature_safe}_h{horizon}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

def create_shap_feature_importance_table(shap_values, X_sample):
    """
    Crée un tableau d'importance des features
    """
    
    # Calculer importance moyenne absolue
    importance = np.abs(shap_values).mean(axis=0)
    
    # Créer DataFrame
    importance_df = pd.DataFrame({
        'Feature': X_sample.columns,
        'Importance_SHAP': importance
    }).sort_values('Importance_SHAP', ascending=False)
    
    return importance_df

# ============================================================================
# ANALYSE COVID
# ============================================================================

def analyze_shap_covid(shap_values, X_sample, feature_cols):
    """
    Analyse l'impact de la variable COVID sur les SHAP values
    """
    
    print(f"\n🦠 Analyse impact COVID-19...")
    
    if 'is_covid_period' not in feature_cols:
        print(f"   ⚠️  Variable 'is_covid_period' introuvable")
        return None
    
    # Index de la feature COVID
    covid_idx = feature_cols.index('is_covid_period')
    
    # SHAP values pour COVID
    covid_shap = shap_values[:, covid_idx]
    
    # Statistiques
    print(f"\n📊 Statistiques SHAP pour COVID-19 :")
    print(f"   Moyenne : {np.mean(covid_shap):.4f}")
    print(f"   Médiane : {np.median(covid_shap):.4f}")
    print(f"   Écart-type : {np.std(covid_shap):.4f}")
    print(f"   Min : {np.min(covid_shap):.4f}")
    print(f"   Max : {np.max(covid_shap):.4f}")
    
    # Créer graphique
    plt.figure(figsize=(10, 6))
    
    covid_values = X_sample['is_covid_period'].values
    
    plt.scatter(covid_values, covid_shap, alpha=0.5, s=20)
    plt.xlabel('is_covid_period (0=Non, 1=Oui)')
    plt.ylabel('SHAP value')
    plt.title('Impact COVID-19 sur les prédictions', fontsize=14, fontweight='bold')
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filename = f'figures/shap_covid_impact.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()
    
    return covid_shap

# ============================================================================
# PIPELINE COMPLET
# ============================================================================

def run_shap_analysis(city, pollutant):
    """
    Pipeline complet d'analyse SHAP
    """
    
    print("\n" + "="*70)
    print(f"🔍 SHAP EXPLAINABILITY - {city.upper()} - {pollutant}")
    print("="*70)
    
    for horizon in HORIZONS:
        
        print(f"\n{'='*70}")
        print(f"📊 HORIZON {horizon}h")
        print(f"{'='*70}")
        
        # Charger modèle et données
        model, X_test, feature_cols = load_model_and_data(city, pollutant, horizon)
        
        if model is None:
            continue
        
        # Calculer SHAP values
        explainer, shap_values, X_sample = compute_shap_values(model, X_test, sample_size=500)
        
        if shap_values is None:
            continue
        
        # Visualisations
        plot_shap_summary(shap_values, X_sample, city, pollutant, horizon)
        plot_shap_bar(shap_values, X_sample, city, pollutant, horizon)
        
        # Waterfall plots (3 exemples)
        for i in [0, 100, 250]:
            if i < len(shap_values):
                plot_shap_waterfall(explainer, shap_values, X_sample, city, pollutant, horizon, idx=i)
        
        # Dependence plots pour top 3 features
        importance_df = create_shap_feature_importance_table(shap_values, X_sample)
        
        top_features = importance_df.head(3)['Feature'].tolist()
        
        for feature in top_features:
            try:
                plot_shap_dependence(shap_values, X_sample, feature, city, pollutant, horizon)
            except:
                print(f"   ⚠️  Impossible de créer dependence plot pour {feature}")
        
        # Sauvegarder tableau d'importance
        os.makedirs('results', exist_ok=True)
        importance_file = f'results/shap_importance_{city.lower()}_h{horizon}.csv'
        importance_df.to_csv(importance_file, index=False)
        print(f"\n💾 Importance SHAP sauvegardée : {importance_file}")
        
        # Analyse COVID (seulement pour h24)
        if horizon == 24:
            analyze_shap_covid(shap_values, X_sample, feature_cols)
    
    print("\n" + "="*70)
    print("✅ ANALYSE SHAP TERMINÉE !")
    print("="*70)
    print(f"\n📊 Graphiques créés dans figures/")
    print(f"📋 Tableaux d'importance dans results/")
    print("\n💡 Interprétation :")
    print("   - Summary plot : Importance globale + impact sur prédictions")
    print("   - Bar plot : Classement des features")
    print("   - Waterfall : Explication d'une prédiction spécifique")
    print("   - Dependence : Relation feature ↔ impact sur prédiction")

# ============================================================================
# EXÉCUTION
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "🔍 " * 25)
    print("SHAP EXPLAINABILITY ANALYSIS")
    print("🔍 " * 25 + "\n")
    
    if not SHAP_AVAILABLE:
        print("="*70)
        print("⚠️  SHAP NON INSTALLÉ")
        print("="*70)
        print("\n📦 Pour installer SHAP :")
        print("   pip install shap")
        print("\n💡 SHAP (SHapley Additive exPlanations) permet de :")
        print("   - Comprendre pourquoi le modèle fait une prédiction")
        print("   - Identifier les features les plus importantes")
        print("   - Analyser l'impact de chaque variable")
        print("="*70)
    else:
        # Exécuter analyse
        run_shap_analysis(CITY, POLLUTANT)
        
        print("\n💡 SHAP vous permet de répondre à :")
        print("   - Quelles features impactent le plus les prédictions ?")
        print("   - Comment chaque feature contribue à une prédiction ?")
        print("   - Quelle est la relation entre features et prédictions ?")
        print("\n🎓 Utilisez ces graphiques dans votre Chapitre 5.3.4 !\n")
