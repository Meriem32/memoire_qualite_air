"""
SCRIPT 1 : TÉLÉCHARGEMENT DONNÉES IRCEL-CELINE
Description : Télécharge les données de qualité de l'air pour Bruxelles, Liège et Anvers (2019-2024)
"""

import requests
import pandas as pd
import time
from datetime import datetime
import os

# CONFIGURATION

# Créer le dossier data s'il n'existe pas
os.makedirs('data', exist_ok=True)

# Période d'étude
START_DATE = "2019-01-01"
END_DATE = "2024-12-31"

# Stations IRCEL-CELINE (exemples - à vérifier sur le site IRCEL)
# Note : Ces IDs sont des exemples. Vous devrez les vérifier sur https://www.irceline.be/
STATIONS = {
    'Bruxelles': {
        'PM2.5': '41B001',  # Exemple d'ID de station
        'PM10': '41B001',
        'NO2': '41B004',
        'O3': '41B006'
    },
    'Liège': {
        'PM2.5': '42R001',  # Exemple
        'PM10': '42R001',
        'NO2': '42R002',
        'O3': '42R003'
    },
    'Anvers': {
        'PM2.5': '42N001',  # Exemple
        'PM10': '42N001',
        'NO2': '42N002',
        'O3': '42N003'
    }
}

# URL de base IRCEL-CELINE
BASE_URL = "https://geo.irceline.be/sos/api/v1/"


# FONCTIONS

def get_ircel_data(station_id, phenomenon, start_date, end_date):
    """
    Télécharge les données IRCEL-CELINE pour une station donnée
    
    Paramètres :
    - station_id : ID de la station (ex: '41B001')
    - phenomenon : Type de polluant ('PM2.5', 'PM10', 'NO2', 'O3')
    - start_date : Date de début (format: 'YYYY-MM-DD')
    - end_date : Date de fin (format: 'YYYY-MM-DD')
    
    Retourne :
    - DataFrame pandas avec les données
    """
    
    print(f"Téléchargement {phenomenon} - Station {station_id}...")
    
    # MÉTHODE 1 : Via l'API officielle (si disponible)
    # Cette URL est un exemple - vérifier la documentation IRCEL
    url = f"{BASE_URL}timeseries/{station_id}/getData"
    
    params = {
        'timespan': f'{start_date}T00:00:00Z/{end_date}T23:59:59Z',
        'format': 'json'
    }
    
    try:
        response = requests.get(url, params=params, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            
            # Conversion en DataFrame
            if 'values' in data:
                df = pd.DataFrame(data['values'])
                df.columns = ['timestamp', phenomenon]
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                
                print(f"{len(df)} enregistrements téléchargés")
                return df
            else:
                print(f" Pas de données disponibles")
                return None
        else:
            print(f" Erreur HTTP {response.status_code}")
            return None
            
    except Exception as e:
        print(f"Erreur : {e}")
        return None

def download_all_data():
    """
    Télécharge toutes les données pour toutes les villes et tous les polluants
    """
    
    print("\n" + "="*70)
    print(" TÉLÉCHARGEMENT DES DONNÉES IRCEL-CELINE")
    print("="*70)
    print(f"Période : {START_DATE} → {END_DATE}")
    print(f"Villes : Bruxelles, Liège, Anvers")
    print(f"Polluants : PM2.5, PM10, NO₂, O₃")
    print("="*70 + "\n")
    
    all_data = {}
    
    for city, stations in STATIONS.items():
        print(f"\n === {city.upper()} ===\n")
        city_data = {}
        
        for pollutant, station_id in stations.items():
            
            # Téléchargement
            df = get_ircel_data(station_id, pollutant, START_DATE, END_DATE)
            
            if df is not None:
                city_data[pollutant] = df
            
            # Pause pour ne pas surcharger l'API
            time.sleep(1)
        
        # Fusion des polluants pour cette ville
        if city_data:
            # Fusionner tous les polluants sur la colonne timestamp
            merged_df = None
            for pollutant, df in city_data.items():
                if merged_df is None:
                    merged_df = df
                else:
                    merged_df = merged_df.merge(df, on='timestamp', how='outer')
            
            # Trier par date
            merged_df = merged_df.sort_values('timestamp')
            
            # Sauvegarder
            filename = f'data/ircel_{city.lower()}_2019-2024.csv'
            merged_df.to_csv(filename, index=False)
            print(f"\n Sauvegardé : {filename}")
            print(f"Dimensions : {merged_df.shape[0]} lignes × {merged_df.shape[1]} colonnes\n")
            
            all_data[city] = merged_df
    
    return all_data


# MÉTHODE ALTERNATIVE : TÉLÉCHARGEMENT MANUEL


def create_sample_data():
    """
    Si l'API ne fonctionne pas, cette fonction crée des données d'exemple
    pour tester le reste du pipeline
    
      À REMPLACER par vraies données IRCEL !
    """
    
    print("\n  MODE DONNÉES D'EXEMPLE (Remplacer par vraies données IRCEL)")
    print("\nCréation de données synthétiques pour tester le pipeline...\n")
    
    # Créer une plage de dates horaires
    date_range = pd.date_range(start=START_DATE, end=END_DATE, freq='H')
    
    for city in ['Bruxelles', 'Liège', 'Anvers']:
        
        # Créer DataFrame avec valeurs aléatoires (JUSTE POUR TESTER)
        df = pd.DataFrame({
            'timestamp': date_range,
            'PM2.5': np.random.uniform(5, 25, len(date_range)),
            'PM10': np.random.uniform(10, 40, len(date_range)),
            'NO2': np.random.uniform(10, 60, len(date_range)),
            'O3': np.random.uniform(20, 100, len(date_range))
        })
        
        # Ajouter quelques valeurs manquantes (réaliste)
        df.loc[df.sample(frac=0.05).index, 'PM2.5'] = None
        
        # Simuler baisse COVID (mars-juin 2020)
        covid_mask = (df['timestamp'] >= '2020-03-15') & (df['timestamp'] <= '2020-06-15')
        df.loc[covid_mask, 'NO2'] *= 0.5  # Réduction 50%
        df.loc[covid_mask, 'PM10'] *= 0.7  # Réduction 30%
        
        # Sauvegarder
        filename = f'data/ircel_{city.lower()}_2019-2024_SAMPLE.csv'
        df.to_csv(filename, index=False)
        print(f" {city} : {filename}")
    
    print("\n N'oubliez pas de remplacer par vraies données IRCEL !\n")

# ============================================================================
# INFORMATIONS IMPORTANTES
# ============================================================================

def print_instructions():
    """
    Affiche les instructions pour obtenir les vraies données IRCEL
    """
    
    print("\n" + "="*70)
    print("COMMENT OBTENIR LES VRAIES DONNÉES IRCEL-CELINE ?")
    print("="*70)
    print("""
OPTION 1 : Téléchargement via le site web (RECOMMANDÉ pour débuter)
--------------------------------------------------------------------
1. Aller sur : https://www.irceline.be/en/air-quality/measurements/
2. Sélectionner la ville (Bruxelles, Liège, Anvers)
3. Sélectionner le polluant (PM2.5, PM10, NO₂, O₃)
4. Sélectionner la période (2019-2024)
5. Télécharger au format CSV
6. Placer les fichiers dans le dossier 'data/'

OPTION 2 : Utilisation de l'API (AVANCÉ)
-----------------------------------------
1. Documentation : https://www.irceline.be/en/documentation/open-data
2. Explorer l'API : https://geo.irceline.be/sos/api/v1/
3. Identifier les bons IDs de station pour chaque ville
4. Modifier les IDs dans STATIONS (lignes 20-40 de ce script)
5. Relancer le script

OPTION 3 : Téléchargement OpenAQ (ALTERNATIVE)
-----------------------------------------------
OpenAQ agrège des données de qualité de l'air mondiales, incluant IRCEL
Site : https://openaq.org/
API : https://docs.openaq.org/

POUR CE SCRIPT :
----------------
1. Si l'API IRCEL fonctionne → Utilisez download_all_data()
2. Sinon → Utilisez create_sample_data() pour tester le pipeline
3. Puis remplacez par vraies données manuellement téléchargées
    """)
    print("="*70 + "\n")

# ============================================================================
# EXÉCUTION PRINCIPALE
# ============================================================================

if __name__ == "__main__":
    
    # Afficher les instructions
    print_instructions()
    
    # Demander à l'utilisateur quelle méthode utiliser
    print("Quelle méthode voulez-vous utiliser ?\n")
    print("1. Téléchargement via API IRCEL (peut ne pas fonctionner)")
    print("2. Créer données d'exemple pour tester (RECOMMANDÉ pour débuter)")
    print("3. Afficher les instructions et quitter")
    
    choice = input("\nVotre choix (1/2/3) : ").strip()
    
    if choice == '1':
        # Essayer de télécharger via API
        data = download_all_data()
        
        if not data:
            print("\n Le téléchargement via API a échoué.")
            print("Utilisez l'option 2 pour créer des données de test,")
            print("puis téléchargez manuellement les vraies données.")
    
    elif choice == '2':
        # Créer données d'exemple
        import numpy as np  # Nécessaire pour données aléatoires
        create_sample_data()
        
        print("\nDonnées d'exemple créées !")
        print("Vous pouvez maintenant tester le pipeline.")
        print("N'oubliez pas de les remplacer par vraies données IRCEL plus tard.")
    
    elif choice == '3':
        print("\n Instructions affichées ci-dessus. À bientôt !")
    
    else:
        print("\n Choix invalide. Relancez le script.")
    
    print("\n" + "="*70)
    print(" SCRIPT TERMINÉ")
    print("="*70)
