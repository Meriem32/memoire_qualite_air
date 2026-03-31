"""
SCRIPT 2 : TÉLÉCHARGEMENT DONNÉES MÉTÉO (OPEN-METEO)
Auteur : Assistant IA
Date : Février 2025
Description : Télécharge les vraies données météorologiques pour Bruxelles, Liège et Anvers (2019-2024)
"""

import requests
import pandas as pd
import time
from datetime import datetime
import os

# ============================================================================
# CONFIGURATION
# ============================================================================

# Créer le dossier data s'il n'existe pas
os.makedirs('data', exist_ok=True)

# Période d'étude
START_DATE = "2019-01-01"
END_DATE = "2024-12-31"

# Coordonnées GPS des villes belges
CITIES = {
    'Bruxelles': {'lat': 50.8503, 'lon': 4.3517},
    'Liège': {'lat': 50.6292, 'lon': 5.5797},
    'Anvers': {'lat': 51.2194, 'lon': 4.4025}
}

# URL de l'API Open-Meteo (Archive historique)
BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Variables météorologiques à télécharger
WEATHER_VARS = [
    "temperature_2m",           # Température à 2m (°C)
    "relative_humidity_2m",     # Humidité relative (%)
    "wind_speed_10m",           # Vitesse du vent à 10m (km/h)
    "wind_direction_10m",       # Direction du vent (°)
    "surface_pressure",         # Pression atmosphérique (hPa)
    "precipitation"             # Précipitations (mm)
]

# ============================================================================
# FONCTIONS
# ============================================================================

def download_weather_data(city, lat, lon, start_date, end_date):
    """
    Télécharge les données météo depuis Open-Meteo
    
    Paramètres :
    - city : Nom de la ville (ex: 'Bruxelles')
    - lat : Latitude (ex: 50.85)
    - lon : Longitude (ex: 4.35)
    - start_date : Date de début (format: 'YYYY-MM-DD')
    - end_date : Date de fin (format: 'YYYY-MM-DD')
    
    Retourne :
    - DataFrame pandas avec les données météo horaires
    """
    
    print(f"\n  Téléchargement météo : {city}")
    print(f" Coordonnées : {lat}°N, {lon}°E")
    print(f" Période : {start_date} → {end_date}")
    
    # Paramètres de la requête API
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": WEATHER_VARS,
        "timezone": "Europe/Brussels"  # Fuseau horaire belge
    }
    
    try:
        # Requête à l'API
        print(" Requête à l'API Open-Meteo...")
        response = requests.get(BASE_URL, params=params, timeout=60)
        
        if response.status_code == 200:
            data = response.json()
            
            # Extraction des données horaires
            if 'hourly' in data:
                hourly = data['hourly']
                
                # Conversion en DataFrame
                df = pd.DataFrame({
                    'timestamp': pd.to_datetime(hourly['time']),
                    'temperature': hourly['temperature_2m'],
                    'humidity': hourly['relative_humidity_2m'],
                    'wind_speed': hourly['wind_speed_10m'],
                    'wind_direction': hourly['wind_direction_10m'],
                    'pressure': hourly['surface_pressure'],
                    'precipitation': hourly['precipitation']
                })
                
                print(f" {len(df):,} enregistrements téléchargés")
                print(f" Période effective : {df['timestamp'].min()} → {df['timestamp'].max()}")
                
                # Statistiques rapides
                print(f"\n Statistiques {city} :")
                print(f"   Température moyenne : {df['temperature'].mean():.1f}°C")
                print(f"   Humidité moyenne : {df['humidity'].mean():.1f}%")
                print(f"   Vent moyen : {df['wind_speed'].mean():.1f} km/h")
                print(f"   Précipitations totales : {df['precipitation'].sum():.1f} mm")
                
                return df
            else:
                print(" Erreur : Pas de données 'hourly' dans la réponse")
                return None
        else:
            print(f" Erreur HTTP {response.status_code}")
            print(f"Message : {response.text[:200]}")
            return None
            
    except requests.exceptions.Timeout:
        print(" Erreur : Timeout (la requête a pris trop de temps)")
        print("Essayez de réduire la période ou réessayez plus tard")
        return None
        
    except Exception as e:
        print(f" Erreur inattendue : {e}")
        return None

def download_all_weather():
    """
    Télécharge les données météo pour toutes les villes
    """
    
    print("\n" + "="*70)
    print("TÉLÉCHARGEMENT DES DONNÉES MÉTÉOROLOGIQUES")
    print("="*70)
    print(f" Période : {START_DATE} → {END_DATE}")
    print(f"  Villes : Bruxelles, Liège, Anvers")
    print(f"  Source : Open-Meteo API (gratuit)")
    print(f" Variables : Température, Humidité, Vent, Pression, Précipitations")
    print("="*70)
    
    all_data = {}
    
    for city, coords in CITIES.items():
        
        # Téléchargement
        df = download_weather_data(
            city, 
            coords['lat'], 
            coords['lon'], 
            START_DATE, 
            END_DATE
        )
        
        if df is not None:
            # Sauvegarder
            filename = f'data/meteo_{city.lower()}_2019-2024.csv'
            df.to_csv(filename, index=False)
            print(f"\n Sauvegardé : {filename}")
            print(f" Dimensions : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
            
            all_data[city] = df
        
        # Pause entre les requêtes (courtoisie API)
        if city != list(CITIES.keys())[-1]:  # Pas de pause après la dernière ville
            print("\nPause 2 secondes...")
            time.sleep(2)
    
    return all_data

def check_data_quality(df, city):
    """
    Vérifie la qualité des données téléchargées
    """
    
    print(f"\n CONTRÔLE QUALITÉ : {city}")
    print("="*50)
    
    # Valeurs manquantes
    missing = df.isnull().sum()
    if missing.any():
        print(" Valeurs manquantes détectées :")
        for col, count in missing.items():
            if count > 0:
                pct = (count / len(df)) * 100
                print(f"   {col}: {count} ({pct:.1f}%)")
    else:
        print(" Aucune valeur manquante")
    
    # Valeurs aberrantes
    print(f"\n Plages de valeurs :")
    print(f"   Température : {df['temperature'].min():.1f}°C → {df['temperature'].max():.1f}°C")
    print(f"   Humidité : {df['humidity'].min():.1f}% → {df['humidity'].max():.1f}%")
    print(f"   Vent : {df['wind_speed'].min():.1f} → {df['wind_speed'].max():.1f} km/h")
    print(f"   Pression : {df['pressure'].min():.1f} → {df['pressure'].max():.1f} hPa")
    
    # Vérifications de cohérence
    warnings = []
    
    if df['temperature'].min() < -30 or df['temperature'].max() > 50:
        warnings.append("Température hors limites réalistes pour la Belgique")
    
    if df['humidity'].min() < 0 or df['humidity'].max() > 100:
        warnings.append("Humidité hors limites (0-100%)")
    
    if df['pressure'].min() < 950 or df['pressure'].max() > 1050:
        warnings.append("Pression atmosphérique inhabituelle")
    
    if warnings:
        print(f"\n  Avertissements :")
        for w in warnings:
            print(f"   - {w}")
    else:
        print(f"\n Toutes les valeurs sont cohérentes")

def create_summary():
    """
    Crée un résumé des données téléchargées
    """
    
    print("\n" + "="*70)
    print(" RÉSUMÉ DES TÉLÉCHARGEMENTS")
    print("="*70)
    
    summary = []
    
    for city in CITIES.keys():
        filename = f'data/meteo_{city.lower()}_2019-2024.csv'
        
        if os.path.exists(filename):
            df = pd.read_csv(filename)
            
            summary.append({
                'Ville': city,
                'Fichier': filename,
                'Lignes': len(df),
                'Colonnes': len(df.columns),
                'Taille': f"{os.path.getsize(filename) / 1024 / 1024:.2f} MB",
                'Période': f"{df['timestamp'].min()} → {df['timestamp'].max()}"
            })
    
    if summary:
        summary_df = pd.DataFrame(summary)
        print(summary_df.to_string(index=False))
    else:
        print("Aucun fichier trouvé")
    
    print("="*70)

# ============================================================================
# FONCTION BONUS : DÉTECTION PÉRIODE COVID
# ============================================================================

def detect_covid_period(df, city):
    """
    Analyse les données pendant la période COVID
    """
    
    print(f"\n ANALYSE PÉRIODE COVID-19 : {city}")
    print("="*50)
    
    # Période de confinement strict en Belgique
    covid_start = "2020-03-15"
    covid_end = "2020-06-15"
    
    # Filtrer les données
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    covid_mask = (df['timestamp'] >= covid_start) & (df['timestamp'] <= covid_end)
    
    covid_period = df[covid_mask]
    normal_period = df[~covid_mask]
    
    if len(covid_period) > 0:
        print(f"\n Confinement : {covid_start} → {covid_end}")
        print(f" {len(covid_period)} observations pendant confinement")
        
        print(f"\n  Température :")
        print(f"   Normale : {normal_period['temperature'].mean():.1f}°C")
        print(f"   COVID : {covid_period['temperature'].mean():.1f}°C")
        
        print(f"\n Vent :")
        print(f"   Normal : {normal_period['wind_speed'].mean():.1f} km/h")
        print(f"   COVID : {covid_period['wind_speed'].mean():.1f} km/h")
        
        print(f"\n  Précipitations :")
        print(f"   Normale : {normal_period['precipitation'].sum():.1f} mm (total)")
        print(f"   COVID : {covid_period['precipitation'].sum():.1f} mm (total période)")
        
        print("\n Note : Ces données météo permettront d'analyser")
        print("   l'impact de la météo vs trafic pendant COVID-19")

# ============================================================================
# EXÉCUTION PRINCIPALE
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "" * 25)
    print("TÉLÉCHARGEMENT DONNÉES MÉTÉO - OPEN-METEO")
    print(" " * 25 + "\n")
    
    # Information importante
    print(" INFORMATION :")
    print("Open-Meteo est une API GRATUITE et SANS CLÉ requise")
    print("Source : https://open-meteo.com")
    print("Les données proviennent de modèles météo réanalysés (ERA5)")
    print("\n Le téléchargement peut prendre 1-2 minutes par ville...")
    print("="*70)
    
    # Demander confirmation
    response = input("\n Lancer le téléchargement ? (o/n) : ").strip().lower()
    
    if response in ['o', 'oui', 'y', 'yes', '']:
        
        # Téléchargement
        print("\n Démarrage du téléchargement...\n")
        data = download_all_weather()
        
        # Contrôle qualité
        if data:
            print("\n" + "="*70)
            print(" CONTRÔLE QUALITÉ")
            print("="*70)
            
            for city, df in data.items():
                check_data_quality(df, city)
                
                # Analyse COVID (bonus)
                detect_covid_period(df, city)
        
        # Résumé final
        create_summary()
        
        print("\n" + "="*70)
        print(" TÉLÉCHARGEMENT TERMINÉ AVEC SUCCÈS !")
        print("="*70)
        print("\n Fichiers créés dans le dossier 'data/' :")
        print("   meteo_bruxelles_2019-2024.csv")
        print("   meteo_liège_2019-2024.csv")
        print("   meteo_anvers_2019-2024.csv")
        print("\n Prochaine étape : Script 3 - Fusion des données\n")
        
    else:
        print("\nTéléchargement annulé")
        print("Relancez le script quand vous êtes prêt(e)")
    
    print("\n" + "=o"*70)
