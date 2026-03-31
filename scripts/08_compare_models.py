"""
SCRIPT 8 : COMPARAISON DES MODÈLES
Auteur : Assistant IA
Date : Février 2025
Description : Compare les performances de tous les modèles
              - ARIMA (baseline)
              - XGBoost (Machine Learning)
              - LSTM (Deep Learning)
              - Visualisations comparatives
              - Tableaux de synthèse
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

CITY = 'Bruxelles'
POLLUTANT = 'PM2.5'
HORIZONS = ['h1', 'h6', 'h24']

# ============================================================================
# CHARGEMENT DES RÉSULTATS
# ============================================================================

def load_all_results(city, pollutant):
    """
    Charge les résultats de tous les modèles
    """
    
    print(f"\n📂 Chargement des résultats pour {city} - {pollutant}")
    print("="*70)
    
    results = {}
    
    # ARIMA
    arima_file = f'results/results_arima_{city.lower()}_{pollutant.lower()}.csv'
    if os.path.exists(arima_file):
        results['ARIMA'] = pd.read_csv(arima_file)
        print(f"   ✅ ARIMA chargé")
    else:
        print(f"   ⚠️  ARIMA non trouvé")
    
    # XGBoost
    xgb_file = f'results/results_xgboost_{city.lower()}_{pollutant.lower()}.csv'
    if os.path.exists(xgb_file):
        results['XGBoost'] = pd.read_csv(xgb_file)
        print(f"   ✅ XGBoost chargé")
    else:
        print(f"   ⚠️  XGBoost non trouvé")
    
    # LSTM
    lstm_file = f'results/results_lstm_{city.lower()}_{pollutant.lower()}.csv'
    if os.path.exists(lstm_file):
        results['LSTM'] = pd.read_csv(lstm_file)
        print(f"   ✅ LSTM chargé")
    else:
        print(f"   ⚠️  LSTM non trouvé")
    
    return results

# ============================================================================
# TABLEAU COMPARATIF
# ============================================================================

def create_comparison_table(results):
    """
    Crée un tableau comparatif complet
    """
    
    print(f"\n📊 TABLEAU COMPARATIF")
    print("="*70)
    
    # Préparer les données
    comparison_data = []
    
    for horizon in HORIZONS:
        horizon_name = horizon.upper()
        
        for model_name, df in results.items():
            
            # Trouver la ligne correspondant à cet horizon
            horizon_row = df[df['Horizon'] == horizon]
            
            if len(horizon_row) > 0:
                row = horizon_row.iloc[0]
                
                # Extraire les métriques
                if model_name == 'ARIMA':
                    rmse = float(row['RMSE']) if 'RMSE' in row else None
                    mae = float(row['MAE']) if 'MAE' in row else None
                    r2 = float(row['R²']) if 'R²' in row else None
                else:
                    rmse = float(row['RMSE_test'])
                    mae = float(row['MAE_test'])
                    r2 = float(row['R²_test'])
                
                comparison_data.append({
                    'Modèle': model_name,
                    'Horizon': horizon_name,
                    'RMSE': rmse,
                    'MAE': mae,
                    'R²': r2
                })
    
    # Créer DataFrame
    comparison_df = pd.DataFrame(comparison_data)
    
    # Afficher
    print("\n" + comparison_df.to_string(index=False))
    
    # Sauvegarder
    os.makedirs('results', exist_ok=True)
    comparison_file = f'results/comparison_all_models.csv'
    comparison_df.to_csv(comparison_file, index=False)
    print(f"\n💾 Sauvegardé : {comparison_file}")
    
    return comparison_df

# ============================================================================
# CLASSEMENT DES MODÈLES
# ============================================================================

def rank_models(comparison_df):
    """
    Classe les modèles par performance
    """
    
    print(f"\n🏆 CLASSEMENT DES MODÈLES")
    print("="*70)
    
    for horizon in HORIZONS:
        horizon_name = horizon.upper()
        
        # Filtrer par horizon
        horizon_df = comparison_df[comparison_df['Horizon'] == horizon_name].copy()
        
        # Trier par R² (descendant = meilleur en premier)
        horizon_df = horizon_df.sort_values('R²', ascending=False)
        
        print(f"\n📊 {horizon_name} :")
        print("-" * 50)
        
        for i, row in enumerate(horizon_df.itertuples(), 1):
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
            r2_value = getattr(row, 'R²', 0)  # Accès sécurisé à la colonne R²
            print(f"{medal} {i}. {row.Modèle:10s} - R²: {r2_value:6.4f} | RMSE: {row.RMSE:6.3f} | MAE: {row.MAE:6.3f}")

# ============================================================================
# VISUALISATIONS
# ============================================================================

def plot_comparison_rmse(comparison_df, city, pollutant):
    """
    Graphique de comparaison des RMSE
    """
    
    print(f"\n📊 Graphique comparaison RMSE...")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Préparer les données
    models = comparison_df['Modèle'].unique()
    horizons_display = {'H1': 1, 'H6': 6, 'H24': 24}
    
    x = np.arange(len(horizons_display))
    width = 0.25
    
    for i, model in enumerate(models):
        model_data = comparison_df[comparison_df['Modèle'] == model]
        
        rmse_values = []
        for h in ['H1', 'H6', 'H24']:
            row = model_data[model_data['Horizon'] == h]
            if len(row) > 0:
                rmse_values.append(row.iloc[0]['RMSE'])
            else:
                rmse_values.append(0)
        
        ax.bar(x + i*width, rmse_values, width, label=model)
    
    ax.set_xlabel('Horizon de prédiction (heures)', fontsize=12)
    ax.set_ylabel('RMSE (µg/m³)', fontsize=12)
    ax.set_title(f'Comparaison RMSE - {city} - {pollutant}', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(['1h', '6h', '24h'])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    filename = f'figures/comparison_rmse_{city.lower()}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

def plot_comparison_r2(comparison_df, city, pollutant):
    """
    Graphique de comparaison des R²
    """
    
    print(f"\n📊 Graphique comparaison R²...")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = comparison_df['Modèle'].unique()
    x = np.arange(3)
    width = 0.25
    
    for i, model in enumerate(models):
        model_data = comparison_df[comparison_df['Modèle'] == model]
        
        r2_values = []
        for h in ['H1', 'H6', 'H24']:
            row = model_data[model_data['Horizon'] == h]
            if len(row) > 0:
                r2_values.append(row.iloc[0]['R²'])
            else:
                r2_values.append(0)
        
        ax.bar(x + i*width, r2_values, width, label=model)
    
    ax.set_xlabel('Horizon de prédiction (heures)', fontsize=12)
    ax.set_ylabel('R² (Coefficient de détermination)', fontsize=12)
    ax.set_title(f'Comparaison R² - {city} - {pollutant}', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(['1h', '6h', '24h'])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0.7, color='r', linestyle='--', alpha=0.5, label='Seuil bon (0.7)')
    
    plt.tight_layout()
    
    filename = f'figures/comparison_r2_{city.lower()}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

def plot_radar_chart(comparison_df, city, pollutant):
    """
    Graphique radar pour comparaison multi-critères
    """
    
    print(f"\n📊 Graphique radar...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw=dict(projection='polar'))
    
    for idx, horizon in enumerate(['H1', 'H6', 'H24']):
        ax = axes[idx]
        
        # Données pour cet horizon
        horizon_data = comparison_df[comparison_df['Horizon'] == horizon]
        
        if len(horizon_data) == 0:
            continue
        
        # Métriques normalisées (0-1)
        models = horizon_data['Modèle'].values
        
        # R² déjà entre 0 et 1
        r2_norm = horizon_data['R²'].values
        
        # RMSE et MAE : inverser et normaliser (plus petit = mieux)
        rmse_values = horizon_data['RMSE'].values
        mae_values = horizon_data['MAE'].values
        
        rmse_norm = 1 - (rmse_values / rmse_values.max())
        mae_norm = 1 - (mae_values / mae_values.max())
        
        # Angles
        angles = np.linspace(0, 2 * np.pi, 3, endpoint=False).tolist()
        angles += angles[:1]
        
        # Pour chaque modèle
        for i, model in enumerate(models):
            values = [r2_norm[i], rmse_norm[i], mae_norm[i]]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model)
            ax.fill(angles, values, alpha=0.15)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(['R²', 'RMSE\n(inversé)', 'MAE\n(inversé)'])
        ax.set_ylim(0, 1)
        ax.set_title(f'Horizon {horizon[1:]}h', fontsize=12, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)
    
    plt.tight_layout()
    
    filename = f'figures/comparison_radar_{city.lower()}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ Sauvegardé : {filename}")
    plt.close()

# ============================================================================
# RAPPORT FINAL
# ============================================================================

def generate_final_report(comparison_df, city, pollutant):
    """
    Génère un rapport final avec recommandations
    """
    
    print(f"\n📋 RAPPORT FINAL")
    print("="*70)
    
    # Meilleur modèle par horizon
    print(f"\n🏆 MEILLEUR MODÈLE PAR HORIZON :")
    print("-" * 50)
    
    for horizon in ['H1', 'H6', 'H24']:
        horizon_data = comparison_df[comparison_df['Horizon'] == horizon]
        
        if len(horizon_data) > 0:
            best = horizon_data.loc[horizon_data['R²'].idxmax()]
            print(f"\n{horizon} : {best['Modèle']}")
            print(f"   R² = {best['R²']:.4f}")
            print(f"   RMSE = {best['RMSE']:.3f} µg/m³")
            print(f"   MAE = {best['MAE']:.3f} µg/m³")
    
    # Meilleur modèle global
    print(f"\n\n🌟 MEILLEUR MODÈLE GLOBAL :")
    print("-" * 50)
    
    # Moyenne des R² par modèle
    avg_r2 = comparison_df.groupby('Modèle')['R²'].mean().sort_values(ascending=False)
    
    best_model = avg_r2.index[0]
    best_r2 = avg_r2.values[0]
    
    print(f"\n{best_model} - R² moyen : {best_r2:.4f}")
    
    # Recommandations
    print(f"\n\n💡 RECOMMANDATIONS :")
    print("-" * 50)
    
    if best_r2 > 0.75:
        print(f"\n✅ Excellentes performances globales (R² > 0.75)")
        print(f"   Le modèle {best_model} est recommandé pour la production")
    elif best_r2 > 0.65:
        print(f"\n✅ Bonnes performances (R² > 0.65)")
        print(f"   Le modèle {best_model} est utilisable en production")
    else:
        print(f"\n⚠️  Performances moyennes (R² < 0.65)")
        print(f"   Envisager d'ajouter plus de features ou de données")
    
    print(f"\n📊 UTILISATION RECOMMANDÉE :")
    print(f"   - Court terme (1-6h) : {avg_r2.index[0]}")
    print(f"   - Long terme (24h) : Vérifier les performances spécifiques")
    
    # Sauvegarder le rapport
    report_file = f'results/rapport_final_{city.lower()}.txt'
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(f"RAPPORT DE COMPARAISON DES MODÈLES\n")
        f.write(f"{'='*70}\n\n")
        f.write(f"Ville : {city}\n")
        f.write(f"Polluant : {pollutant}\n")
        f.write(f"Date : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(comparison_df.to_string(index=False))
        f.write(f"\n\n{'='*70}\n")
        f.write(f"MEILLEUR MODÈLE GLOBAL : {best_model} (R² moyen = {best_r2:.4f})\n")
        f.write(f"{'='*70}\n")
    
    print(f"\n💾 Rapport sauvegardé : {report_file}")

# ============================================================================
# EXÉCUTION PRINCIPALE
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "📊 " * 25)
    print("COMPARAISON DES MODÈLES")
    print("📊 " * 25 + "\n")
    
    # Charger résultats
    results = load_all_results(CITY, POLLUTANT)
    
    if len(results) == 0:
        print("\n❌ Aucun résultat trouvé")
        print("Assurez-vous d'avoir exécuté les scripts 5, 6 et 7")
    else:
        # Créer tableau comparatif
        comparison_df = create_comparison_table(results)
        
        # Classement
        rank_models(comparison_df)
        
        # Visualisations
        plot_comparison_rmse(comparison_df, CITY, POLLUTANT)
        plot_comparison_r2(comparison_df, CITY, POLLUTANT)
        plot_radar_chart(comparison_df, CITY, POLLUTANT)
        
        # Rapport final
        generate_final_report(comparison_df, CITY, POLLUTANT)
        
    print("\n" + "="*70)
    print("✅ COMPARAISON TERMINÉE AVEC SUCCÈS !")
    print("="*70)
    print(f"\n📊 3 graphiques créés dans figures/")
    print(f"📋 Rapport final dans results/")
    print("\n💡 Prochaine étape : Script 9 - Chatbot\n")
