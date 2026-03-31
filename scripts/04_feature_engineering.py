"""
SCRIPT 4 : FEATURE ENGINEERING AVANCÉ
Auteur : Assistant IA
Date : Février 2025
Description : Création de features avancées pour la prédiction ML
              - Variables lag (t-1, t-6, t-24)
              - Moyennes mobiles
              - Variables cycliques (sin/cos)
              - Train/Test split temporel
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

# Configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

# Villes à traiter
CITIES = ['Bruxelles', 'Liège', 'Anvers']

# Polluants à prédire
POLLUTANTS = ['PM2.5', 'PM10', 'NO2', 'O3']

# Configuration des lags (heures précédentes)
LAG_HOURS = [1, 3, 6, 12, 24]  # t-1h, t-3h, t-6h, t-12h, t-24h

# Configuration des moyennes mobiles (fenêtres en heures)
ROLLING_WINDOWS = [3, 6, 12, 24]  # 3h, 6h, 12h, 24h

# Train/Test split (temporel)
TEST_SIZE = 0.2  # 20% pour le test (derniers 20% chronologiquement)

# ============================================================================
# FONCTIONS DE FEATURE ENGINEERING
# ============================================================================

def create_lag_features(df, pollutants, lags):
    """
    Crée des features lag (valeurs précédentes)
    
    Exemple : PM2.5_lag_1 = valeur de PM2.5 à t-1 heure
    """
    
    print(f"\nCréation des features LAG...")
    
    df_lagged = df.copy()
    
    for pollutant in pollutants:
        if pollutant in df.columns:
            for lag in lags:
                col_name = f'{pollutant}_lag_{lag}'
                df_lagged[col_name] = df[pollutant].shift(lag)
                print(f"   {col_name}")
    
    # Compter les features créées
    lag_features = [col for col in df_lagged.columns if 'lag' in col]
    print(f"\n {len(lag_features)} features lag créées")
    
    return df_lagged

def create_rolling_features(df, pollutants, windows):
    """
    Crée des moyennes mobiles
    
    Exemple : PM2.5_rolling_3 = moyenne de PM2.5 sur les 3 dernières heures
    """
    
    print(f"\n Création des moyennes mobiles...")
    
    df_rolling = df.copy()
    
    for pollutant in pollutants:
        if pollutant in df.columns:
            for window in windows:
                # Moyenne mobile
                col_mean = f'{pollutant}_rolling_mean_{window}'
                df_rolling[col_mean] = df[pollutant].rolling(window=window, min_periods=1).mean()
                
                # Écart-type mobile (volatilité)
                col_std = f'{pollutant}_rolling_std_{window}'
                df_rolling[col_std] = df[pollutant].rolling(window=window, min_periods=1).std()
                
                print(f"    {col_mean}, {col_std}")
    
    # Compter les features créées
    rolling_features = [col for col in df_rolling.columns if 'rolling' in col]
    print(f"\n {len(rolling_features)} features rolling créées")
    
    return df_rolling

def create_cyclical_features(df):
    """
    Crée des variables cycliques avec sin/cos
    
    Pourquoi ? Les heures/mois sont cycliques (23h → 0h sont proches)
    sin/cos permettent au modèle de comprendre cette cyclicité
    """
    
    print(f"\n Création des features cycliques...")
    
    df_cyclic = df.copy()
    
    # Heure (0-23)
    df_cyclic['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df_cyclic['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # Jour de la semaine (0-6)
    df_cyclic['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df_cyclic['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Mois (1-12)
    df_cyclic['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df_cyclic['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Jour de l'année (1-365)
    df_cyclic['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df_cyclic['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    
    print(f"    hour_sin, hour_cos")
    print(f"    day_of_week_sin, day_of_week_cos")
    print(f"    month_sin, month_cos")
    print(f"    day_of_year_sin, day_of_year_cos")
    
    print(f"\n 8 features cycliques créées")
    
    return df_cyclic

def create_interaction_features(df):
    """
    Crée des features d'interaction (produits de variables)
    
    Exemple : temperature × humidity peut capturer des effets combinés
    """
    
    print(f"\n Création des features d'interaction...")
    
    df_interact = df.copy()
    
    # Température × Humidité (sensation thermique)
    if 'temperature' in df.columns and 'humidity' in df.columns:
        df_interact['temp_humidity'] = df['temperature'] * df['humidity']
        print(f"    temp_humidity")
    
    # Vent × Direction (vecteur de vent)
    if 'wind_speed' in df.columns and 'wind_direction' in df.columns:
        df_interact['wind_x'] = df['wind_speed'] * np.cos(np.radians(df['wind_direction']))
        df_interact['wind_y'] = df['wind_speed'] * np.sin(np.radians(df['wind_direction']))
        print(f"    wind_x, wind_y")
    
    # Température × Rush hour (pollution + trafic)
    if 'temperature' in df.columns and 'is_rush_hour' in df.columns:
        df_interact['temp_rush'] = df['temperature'] * df['is_rush_hour']
        print(f"    temp_rush")
    
    # Pluie × Weekend
    if 'precipitation' in df.columns and 'is_weekend' in df.columns:
        df_interact['rain_weekend'] = df['precipitation'] * df['is_weekend']
        print(f"    rain_weekend")
    
    interaction_features = [col for col in df_interact.columns 
                           if col in ['temp_humidity', 'wind_x', 'wind_y', 'temp_rush', 'rain_weekend']]
    print(f"\n {len(interaction_features)} features d'interaction créées")
    
    return df_interact

def create_diff_features(df, pollutants):
    """
    Crée des features de différence (variation entre t et t-1)
    
    Utile pour détecter les tendances rapides
    """
    
    print(f"\n Création des features de différence...")
    
    df_diff = df.copy()
    
    for pollutant in pollutants:
        if pollutant in df.columns:
            # Différence absolue
            col_diff = f'{pollutant}_diff_1'
            df_diff[col_diff] = df[pollutant].diff()
            
            # Différence en pourcentage
            col_pct = f'{pollutant}_pct_change_1'
            df_diff[col_pct] = df[pollutant].pct_change()
            
            print(f"    {col_diff}, {col_pct}")
    
    diff_features = [col for col in df_diff.columns if 'diff' in col or 'pct_change' in col]
    print(f"\n {len(diff_features)} features de différence créées")
    
    return df_diff

def process_city_features(city):
    """
    Pipeline complet de feature engineering pour une ville
    """
    
    print("\n" + "="*70)
    print(f"  FEATURE ENGINEERING : {city.upper()}")
    print("="*70)
    
    # 1. Charger les données fusionnées
    print(f"\n Chargement des données...")
    filepath = f'data/processed/{city.lower()}_complete_2019-2024.csv'
    
    if not os.path.exists(filepath):
        print(f" Fichier introuvable : {filepath}")
        print(f" Exécutez d'abord le Script 3 (fusion)")
        return None
    
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    print(f"    {len(df):,} lignes chargées")
    print(f"     Colonnes initiales : {len(df.columns)}")
    
    # 2. Créer les features
    df = create_lag_features(df, POLLUTANTS, LAG_HOURS)
    df = create_rolling_features(df, POLLUTANTS, ROLLING_WINDOWS)
    df = create_cyclical_features(df)
    df = create_interaction_features(df)
    df = create_diff_features(df, POLLUTANTS)
    
    # 3. Supprimer les lignes avec NaN (dues aux lags)
    print(f"\n Nettoyage des valeurs manquantes...")
    print(f"   Lignes avant : {len(df):,}")
    
    df_clean = df.dropna()
    
    print(f"   Lignes après : {len(df_clean):,}")
    print(f"   Lignes supprimées : {len(df) - len(df_clean):,}")
    print(f"   Colonnes finales : {len(df_clean.columns)}")
    
    # 4. Train/Test split temporel
    print(f"\n  Train/Test split (temporel)...")
    
    # Calculer l'index de séparation
    split_idx = int(len(df_clean) * (1 - TEST_SIZE))
    
    train = df_clean.iloc[:split_idx].copy()
    test = df_clean.iloc[split_idx:].copy()
    
    print(f"    Train : {len(train):,} lignes ({(1-TEST_SIZE)*100:.0f}%)")
    print(f"      Période : {train['timestamp'].min()} → {train['timestamp'].max()}")
    
    print(f"    Test : {len(test):,} lignes ({TEST_SIZE*100:.0f}%)")
    print(f"      Période : {test['timestamp'].min()} → {test['timestamp'].max()}")
    
    # 5. Sauvegarder
    print(f"\n Sauvegarde des données...")
    
    # Dataset complet avec features
    features_file = f'data/features/{city.lower()}_features_2019-2024.csv'
    df_clean.to_csv(features_file, index=False)
    print(f"    {features_file}")
    
    # Train set
    train_file = f'data/features/{city.lower()}_train.csv'
    train.to_csv(train_file, index=False)
    print(f"    {train_file}")
    
    # Test set
    test_file = f'data/features/{city.lower()}_test.csv'
    test.to_csv(test_file, index=False)
    print(f"    {test_file}")
    
    # 6. Résumé
    print(f"\n RÉSUMÉ {city} :")
    print(f"   Features totales : {len(df_clean.columns)}")
    print(f"   Features originales : ~11")
    print(f"   Features créées : ~{len(df_clean.columns) - 11}")
    
    return df_clean, train, test

def create_feature_importance_plot(df, city):
    """
    Crée un graphique montrant les corrélations des features avec les polluants
    """
    
    print(f"\n Création du graphique de corrélations...")
    
    # Sélectionner toutes les features (sauf timestamp)
    feature_cols = [col for col in df.columns if col not in ['timestamp', 'year', 'month', 'day']]
    
    # Calculer les corrélations avec PM2.5 (exemple)
    if 'PM2.5' in df.columns:
        correlations = df[feature_cols].corrwith(df['PM2.5']).sort_values(ascending=False)
        
        # Top 20 corrélations
        top_20 = correlations.head(20)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        top_20.plot(kind='barh', ax=ax, color='steelblue')
        ax.set_title(f'Top 20 Features corrélées avec PM2.5 - {city}', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Corrélation')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'figures/{city.lower()}_feature_correlations.png', dpi=300, bbox_inches='tight')
        print(f"    figures/{city.lower()}_feature_correlations.png")
        plt.close()

def create_final_report(results):
    """
    Crée un rapport récapitulatif
    """
    
    print("\n" + "="*70)
    print(" RAPPORT FINAL - FEATURE ENGINEERING")
    print("="*70)
    
    print("\n Résumé par ville :")
    
    for city, data in results.items():
        if data is not None:
            df, train, test = data
            print(f"\n {city} :")
            print(f"   Dataset complet : {len(df):,} lignes × {len(df.columns)} colonnes")
            print(f"   Train : {len(train):,} lignes")
            print(f"   Test : {len(test):,} lignes")
    
    print("\n Fichiers créés dans 'data/features/' :")
    
    feature_files = [f for f in os.listdir('data/features') if f.endswith('.csv')]
    for file in sorted(feature_files):
        size_mb = os.path.getsize(f'data/features/{file}') / 1024 / 1024
        print(f"    {file} ({size_mb:.2f} MB)")
    
    print("\n" + "="*70)
    print(" PROCHAINES ÉTAPES :")
    print("="*70)
    print("\n1. Script 5 : Baseline ARIMA")
    print("2. Script 6 : XGBoost (Machine Learning)")
    print("3. Script 7 : LSTM (Deep Learning)")
    print("4. Script 8 : Comparaison des modèles\n")

# ============================================================================
# EXÉCUTION PRINCIPALE
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + " " * 25)
    print("FEATURE ENGINEERING AVANCÉ")
    print(" " * 25 + "\n")
    
    print(" Ce script va créer :")
    print("   - Features lag (t-1, t-3, t-6, t-12, t-24)")
    print("   - Moyennes mobiles (3h, 6h, 12h, 24h)")
    print("   - Variables cycliques (sin/cos)")
    print("   - Features d'interaction")
    print("   - Features de différence")
    print("   - Train/Test split (80/20)")
    print("\n" + "="*70)
    
    # Créer le dossier features s'il n'existe pas
    os.makedirs('data/features', exist_ok=True)
    
    # Traiter chaque ville
    results = {}
    
    for city in CITIES:
        result = process_city_features(city)
        
        if result is not None:
            df, train, test = result
            results[city] = (df, train, test)
            
            # Créer graphique de corrélations
            create_feature_importance_plot(df, city)
    
    # Rapport final
    if results:
        create_final_report(results)
        
        print("\n" + "="*70)
        print(" FEATURE ENGINEERING TERMINÉ AVEC SUCCÈS !")
        print("="*70)
        print(f"\n {len(results)} ville(s) traitée(s)")
        print("\n Vous êtes maintenant prêt(e) pour la modélisation ML !")
        print("\n")
    else:
        print("\n Aucune ville n'a pu être traitée")
        print("Vérifiez que le Script 3 (fusion) a bien été exécuté")
