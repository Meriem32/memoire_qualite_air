"""
SCRIPT 3 : FUSION DES DONNÉES IRCEL + MÉTÉO
Auteur : Assistant IA
Date : Février 2025
Description : Fusionne les données de qualité de l'air et météo pour chaque ville
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

# Configuration des graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

# Créer les dossiers nécessaires
os.makedirs('data/processed', exist_ok=True)
os.makedirs('figures', exist_ok=True)

# Villes à traiter
CITIES = ['Bruxelles', 'Liège', 'Anvers']

# ============================================================================
# FONCTIONS DE FUSION
# ============================================================================

def load_data(city):
    """
    Charge les données IRCEL et météo pour une ville
    
    Paramètres :
    - city : Nom de la ville
    
    Retourne :
    - df_ircel : DataFrame qualité de l'air
    - df_meteo : DataFrame météo
    """
    
    print(f"\n Chargement des données : {city}")
    print("="*50)
    
   # Chemins des fichiers (dans le sous-dossier raw/)
    ircel_file = f'data/raw/ircel_{city.lower()}_2019-2024.csv'
    meteo_file = f'data/raw/meteo_{city.lower()}_2019-2024.csv'
    
    # Vérifier que les fichiers existent
    if not os.path.exists(ircel_file):
        print(f"Fichier IRCEL introuvable : {ircel_file}")
        return None, None
    
    if not os.path.exists(meteo_file):
        print(f"Fichier météo introuvable : {meteo_file}")
        return None, None
    
    # Charger IRCEL
    print(f" Chargement IRCEL...")
    df_ircel = pd.read_csv(ircel_file)
    df_ircel['timestamp'] = pd.to_datetime(df_ircel['timestamp'])
    print(f"    {len(df_ircel):,} enregistrements")
    print(f"    Colonnes : {list(df_ircel.columns)}")
    
    # Charger météo
    print(f" Chargement météo...")
    df_meteo = pd.read_csv(meteo_file)
    df_meteo['timestamp'] = pd.to_datetime(df_meteo['timestamp'])
    print(f"    {len(df_meteo):,} enregistrements")
    print(f"    Colonnes : {list(df_meteo.columns)}")
    
    return df_ircel, df_meteo

def merge_data(df_ircel, df_meteo, city):
    """
    Fusionne les données IRCEL et météo
    
    Paramètres :
    - df_ircel : DataFrame qualité de l'air
    - df_meteo : DataFrame météo
    - city : Nom de la ville
    
    Retourne :
    - df_merged : DataFrame fusionné
    """
    
    print(f"\n Fusion des données : {city}")
    print("="*50)
    
    # Fusion sur la colonne timestamp
    df_merged = df_ircel.merge(
        df_meteo, 
        on='timestamp', 
        how='inner'  # Garde seulement les timestamps communs
    )
    
    print(f"Fusion réussie")
    print(f"Lignes fusionnées : {len(df_merged):,}")
    print(f"Colonnes totales : {len(df_merged.columns)}")
    print(f"Liste des colonnes :")
    for col in df_merged.columns:
        print(f"   - {col}")
    
    # Vérifier la période couverte
    print(f"\n Période couverte :")
    print(f"   Début : {df_merged['timestamp'].min()}")
    print(f"   Fin : {df_merged['timestamp'].max()}")
    print(f"   Durée : {(df_merged['timestamp'].max() - df_merged['timestamp'].min()).days} jours")
    
    return df_merged

def check_missing_values(df, city):
    """
    Vérifie et affiche les valeurs manquantes
    """
    
    print(f"\n Analyse des valeurs manquantes : {city}")
    print("="*50)
    
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    
    # Créer un DataFrame pour affichage
    missing_df = pd.DataFrame({
        'Colonne': missing.index,
        'Valeurs manquantes': missing.values,
        'Pourcentage': missing_pct.values
    })
    
    # Filtrer seulement les colonnes avec valeurs manquantes
    missing_df = missing_df[missing_df['Valeurs manquantes'] > 0]
    
    if len(missing_df) > 0:
        print("Valeurs manquantes détectées :\n")
        print(missing_df.to_string(index=False))
        
        total_missing = missing.sum()
        total_values = len(df) * len(df.columns)
        pct_total = (total_missing / total_values) * 100
        
        print(f"\n Total : {total_missing:,} valeurs manquantes ({pct_total:.2f}%)")
    else:
        print(" Aucune valeur manquante !")
    
    return missing_df

def create_time_features(df):
    """
    Crée des variables temporelles (heure, jour, mois, saison)
    """
    
    print(f"\nCréation des variables temporelles...")
    
    # Extraire les composantes temporelles
    df['year'] = df['timestamp'].dt.year
    df['month'] = df['timestamp'].dt.month
    df['day'] = df['timestamp'].dt.day
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek  # 0=Lundi, 6=Dimanche
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    
    # Indicateur weekend
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Indicateur heure de pointe
    df['is_rush_hour'] = (
        ((df['hour'] >= 7) & (df['hour'] <= 9)) |  # Matin
        ((df['hour'] >= 17) & (df['hour'] <= 19))  # Soir
    ).astype(int)
    
    # Saison (1=Hiver, 2=Printemps, 3=Été, 4=Automne)
    df['season'] = df['month'].apply(lambda x: 
        1 if x in [12, 1, 2] else
        2 if x in [3, 4, 5] else
        3 if x in [6, 7, 8] else
        4
    )
    
    # Indicateur période COVID
    covid_start = pd.Timestamp('2020-03-15')
    covid_end = pd.Timestamp('2021-06-30')
    df['is_covid_period'] = (
        (df['timestamp'] >= covid_start) & 
        (df['timestamp'] <= covid_end)
    ).astype(int)
    
    print(f"   Variables temporelles créées :")
    print(f"   year, month, day, hour")
    print(f"   day_of_week, day_of_year")
    print(f"   is_weekend (0/1)")
    print(f"   is_rush_hour (0/1)")
    print(f"   season (1-4)")
    print(f"   is_covid_period (0/1)")
    
    return df

def save_processed_data(df, city):
    """
    Sauvegarde les données fusionnées
    """
    
    filename = f'data/processed/{city.lower()}_complete_2019-2024.csv'
    df.to_csv(filename, index=False)
    
    print(f"\n Données sauvegardées : {filename}")
    print(f" Dimensions finales : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    
    # Taille du fichier
    size_mb = os.path.getsize(filename) / 1024 / 1024
    print(f" Taille du fichier : {size_mb:.2f} MB")

def create_summary_statistics(df, city):
    """
    Crée des statistiques descriptives
    """
    
    print(f"\n STATISTIQUES DESCRIPTIVES : {city}")
    print("="*50)
    
    # Colonnes numériques (exclure timestamp et indicateurs)
    numeric_cols = ['PM2.5', 'PM10', 'NO2', 'O3', 
                   'temperature', 'humidity', 'wind_speed', 
                   'pressure', 'precipitation']
    
    # Filtrer les colonnes qui existent vraiment
    numeric_cols = [col for col in numeric_cols if col in df.columns]
    
    # Statistiques
    stats = df[numeric_cols].describe()
    
    print("\n" + stats.to_string())
    
    return stats

# ============================================================================
# FONCTION DE VISUALISATION
# ============================================================================

def create_visualizations(df, city):
    """
    Crée des visualisations des données fusionnées
    """
    
    print(f"\n Création des visualisations : {city}")
    print("="*50)
    
    # Figure 1 : Évolution temporelle des polluants
    print("    Graphique 1 : Évolution des polluants...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Évolution des polluants - {city} (2019-2024)', 
                 fontsize=16, fontweight='bold')
    
    # Échantillonner les données (1 point par jour pour lisibilité)
    df_daily = df.set_index('timestamp').resample('D').mean()
    
    # PM2.5
    axes[0, 0].plot(df_daily.index, df_daily['PM2.5'], linewidth=0.8, alpha=0.7)
    axes[0, 0].set_title('PM2.5 (µg/m³)')
    axes[0, 0].set_ylabel('Concentration')
    axes[0, 0].grid(True, alpha=0.3)
    
    # PM10
    axes[0, 1].plot(df_daily.index, df_daily['PM10'], linewidth=0.8, alpha=0.7, color='orange')
    axes[0, 1].set_title('PM10 (µg/m³)')
    axes[0, 1].set_ylabel('Concentration')
    axes[0, 1].grid(True, alpha=0.3)
    
    # NO2
    axes[1, 0].plot(df_daily.index, df_daily['NO2'], linewidth=0.8, alpha=0.7, color='red')
    axes[1, 0].set_title('NO₂ (µg/m³)')
    axes[1, 0].set_ylabel('Concentration')
    axes[1, 0].set_xlabel('Date')
    axes[1, 0].grid(True, alpha=0.3)
    
    # O3
    axes[1, 1].plot(df_daily.index, df_daily['O3'], linewidth=0.8, alpha=0.7, color='green')
    axes[1, 1].set_title('O₃ (µg/m³)')
    axes[1, 1].set_ylabel('Concentration')
    axes[1, 1].set_xlabel('Date')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'figures/{city.lower()}_polluants_evolution.png', dpi=300, bbox_inches='tight')
    print(f"    Sauvegardé : figures/{city.lower()}_polluants_evolution.png")
    plt.close()
    
    # Figure 2 : Impact COVID sur NO2
    print("    Graphique 2 : Impact COVID-19...")
    
    fig, ax = plt.subplots(figsize=(15, 6))
    
    # Données avant, pendant et après COVID
    df_daily = df.set_index('timestamp').resample('D').mean()
    
    ax.plot(df_daily.index, df_daily['NO2'], linewidth=1, alpha=0.7, label='NO₂')
    
    # Zone COVID
    covid_start = pd.Timestamp('2020-03-15')
    covid_end = pd.Timestamp('2021-06-30')
    ax.axvspan(covid_start, covid_end, alpha=0.2, color='red', label='Période COVID-19')
    
    ax.set_title(f'Impact COVID-19 sur NO₂ - {city}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('NO₂ (µg/m³)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'figures/{city.lower()}_covid_impact.png', dpi=300, bbox_inches='tight')
    print(f"    Sauvegardé : figures/{city.lower()}_covid_impact.png")
    plt.close()
    
    # Figure 3 : Corrélations
    print("    Graphique 3 : Matrice de corrélations...")
    
    # Sélectionner les colonnes pour corrélation
    corr_cols = ['PM2.5', 'PM10', 'NO2', 'O3', 
                 'temperature', 'humidity', 'wind_speed', 
                 'pressure', 'precipitation']
    
    corr_cols = [col for col in corr_cols if col in df.columns]
    
    correlation_matrix = df[corr_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, ax=ax, cbar_kws={'label': 'Corrélation'})
    ax.set_title(f'Matrice de corrélations - {city}', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'figures/{city.lower()}_correlations.png', dpi=300, bbox_inches='tight')
    print(f"    Sauvegardé : figures/{city.lower()}_correlations.png")
    plt.close()
    
    print(f"\n Toutes les visualisations créées pour {city} !")

# ============================================================================
# FONCTION PRINCIPALE
# ============================================================================

def process_city(city):
    """
    Traite une ville complète : chargement, fusion, nettoyage, visualisation
    """
    
    print("\n" + "="*70)
    print(f"  TRAITEMENT : {city.upper()}")
    print("="*70)
    
    # 1. Chargement
    df_ircel, df_meteo = load_data(city)
    
    if df_ircel is None or df_meteo is None:
        print(f"\n Impossible de traiter {city} - Fichiers manquants")
        return None
    
    # 2. Fusion
    df = merge_data(df_ircel, df_meteo, city)
    
    # 3. Vérification valeurs manquantes
    missing_df = check_missing_values(df, city)
    
    # 4. Création variables temporelles
    df = create_time_features(df)
    
    # 5. Statistiques descriptives
    stats = create_summary_statistics(df, city)
    
    # 6. Sauvegarde
    save_processed_data(df, city)
    
    # 7. Visualisations
    create_visualizations(df, city)
    
    print(f"\n Traitement terminé pour {city} !")
    
    return df

def create_final_report():
    """
    Crée un rapport récapitulatif
    """
    
    print("\n" + "="*70)
    print(" RAPPORT FINAL")
    print("="*70)
    
    print("\n Fichiers créés dans 'data/processed/' :")
    
    for city in CITIES:
        filename = f'data/processed/{city.lower()}_complete_2019-2024.csv'
        if os.path.exists(filename):
            size_mb = os.path.getsize(filename) / 1024 / 1024
            df = pd.read_csv(filename)
            print(f"\n {city} :")
            print(f"   Fichier : {filename}")
            print(f"   Lignes : {len(df):,}")
            print(f"   Colonnes : {len(df.columns)}")
            print(f"   Taille : {size_mb:.2f} MB")
    
    print("\n Visualisations créées dans 'figures/' :")
    
    for city in CITIES:
        city_lower = city.lower()
        files = [
            f'{city_lower}_polluants_evolution.png',
            f'{city_lower}_covid_impact.png',
            f'{city_lower}_correlations.png'
        ]
        
        for file in files:
            filepath = f'figures/{file}'
            if os.path.exists(filepath):
                print(f"    {file}")
    
    print("\n" + "="*70)
    print(" PROCHAINES ÉTAPES :")
    print("="*70)
    print("\n1. Script 4 : Feature Engineering avancé (lags, moyennes mobiles)")
    print("2. Script 5 : Modèle Baseline (ARIMA)")
    print("3. Script 6 : Machine Learning (XGBoost)")
    print("4. Script 7 : Deep Learning (LSTM)")
    print("\n")

# ============================================================================
# EXÉCUTION PRINCIPALE
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + " " * 25)
    print("FUSION DES DONNÉES IRCEL + MÉTÉO")
    print(" " * 25 + "\n")
    
    # Vérifier que les dossiers existent
    if not os.path.exists('data'):
        print("Erreur : Le dossier 'data/' n'existe pas")
        print("Assurez-vous d'avoir exécuté les scripts 1 et 2 d'abord")
        exit(1)
    
    # Traiter chaque ville
    results = {}
    
    for city in CITIES:
        df = process_city(city)
        if df is not None:
            results[city] = df
    
    # Rapport final
    if results:
        create_final_report()
        
        print("\n" + "="*70)
        print(" FUSION TERMINÉE AVEC SUCCÈS !")
        print("="*70)
        print(f"\n {len(results)} ville(s) traitée(s) avec succès")
        print("\n Vous pouvez maintenant passer au feature engineering !")
        print("\n")
    else:
        print("\n Aucune ville n'a pu être traitée")
        print("Vérifiez que les scripts 1 et 2 ont bien été exécutés")
