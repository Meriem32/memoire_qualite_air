"""
SCRIPT DE VÉRIFICATION - QUALITÉ DES DONNÉES
Auteur : Assistant IA
Date : Février 2025
Description : Vérifie la qualité des données avant modélisation
"""

import pandas as pd
import numpy as np
import os

# ============================================================================
# VÉRIFICATION QUALITÉ
# ============================================================================

def check_data_quality_detailed(filepath):
    """
    Vérifie en détail la qualité d'un fichier de données
    """
    
    print(f"\n{'='*70}")
    print(f"🔍 VÉRIFICATION : {os.path.basename(filepath)}")
    print(f"{'='*70}")
    
    if not os.path.exists(filepath):
        print(f"❌ Fichier introuvable : {filepath}")
        return False
    
    # Charger
    df = pd.read_csv(filepath)
    
    print(f"\n📊 INFORMATIONS GÉNÉRALES :")
    print(f"   Lignes : {len(df):,}")
    print(f"   Colonnes : {len(df.columns)}")
    print(f"   Taille mémoire : {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # 1. VALEURS MANQUANTES
    print(f"\n🔍 1. VALEURS MANQUANTES :")
    missing = df.isnull().sum()
    
    if missing.sum() == 0:
        print(f"   ✅ AUCUNE valeur manquante ! Dataset parfait !")
    else:
        print(f"   ⚠️  Valeurs manquantes détectées :")
        for col, count in missing[missing > 0].items():
            pct = (count / len(df)) * 100
            print(f"      {col}: {count} ({pct:.2f}%)")
    
    # 2. VALEURS ABERRANTES (pour polluants)
    print(f"\n🔍 2. VALEURS ABERRANTES (POLLUANTS) :")
    
    pollutants = ['PM2.5', 'PM10', 'NO2', 'O3']
    all_clean = True
    
    for pollutant in pollutants:
        if pollutant in df.columns:
            # Plages acceptables
            ranges = {
                'PM2.5': (0, 500),
                'PM10': (0, 600),
                'NO2': (0, 400),
                'O3': (0, 300)
            }
            
            min_val, max_val = ranges.get(pollutant, (0, 1000))
            
            # Vérifier
            below = (df[pollutant] < min_val).sum()
            above = (df[pollutant] > max_val).sum()
            
            if below > 0 or above > 0:
                print(f"   ⚠️  {pollutant}:")
                if below > 0:
                    print(f"      < {min_val}: {below} valeurs")
                if above > 0:
                    print(f"      > {max_val}: {above} valeurs")
                all_clean = False
            else:
                print(f"   ✅ {pollutant}: Toutes les valeurs dans plage acceptable [{min_val}, {max_val}]")
    
    if all_clean:
        print(f"   ✅ AUCUNE valeur aberrante détectée !")
    
    # 3. VALEURS ABERRANTES (météo)
    print(f"\n🔍 3. VALEURS ABERRANTES (MÉTÉO) :")
    
    meteo_vars = {
        'temperature': (-40, 50),
        'humidity': (0, 100),
        'wind_speed': (0, 150),
        'pressure': (950, 1050),
        'precipitation': (0, 100)
    }
    
    all_meteo_clean = True
    
    for var, (min_val, max_val) in meteo_vars.items():
        if var in df.columns:
            below = (df[var] < min_val).sum()
            above = (df[var] > max_val).sum()
            
            if below > 0 or above > 0:
                print(f"   ⚠️  {var}:")
                if below > 0:
                    print(f"      < {min_val}: {below} valeurs")
                if above > 0:
                    print(f"      > {max_val}: {above} valeurs")
                all_meteo_clean = False
            else:
                print(f"   ✅ {var}: OK")
    
    if all_meteo_clean:
        print(f"   ✅ AUCUNE valeur météo aberrante !")
    
    # 4. OUTLIERS (méthode IQR)
    print(f"\n🔍 4. OUTLIERS (méthode IQR) :")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    # Exclure les colonnes timestamp et indicateurs
    numeric_cols = [col for col in numeric_cols if col not in ['year', 'month', 'day', 'hour', 'is_weekend', 'is_rush_hour', 'season', 'is_covid_period']]
    
    total_outliers = 0
    
    for col in numeric_cols[:10]:  # Limiter à 10 colonnes pour lisibilité
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            
            outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            
            if outliers > 0:
                pct = (outliers / len(df)) * 100
                print(f"   ⚠️  {col}: {outliers} outliers ({pct:.2f}%)")
                total_outliers += outliers
    
    if total_outliers == 0:
        print(f"   ✅ Pas d'outliers significatifs détectés !")
    else:
        pct_total = (total_outliers / len(df)) * 100
        print(f"\n   📊 Total outliers : {total_outliers} ({pct_total:.2f}% du dataset)")
        
        if pct_total < 5:
            print(f"   ✅ Taux d'outliers acceptable (< 5%)")
        else:
            print(f"   ⚠️  Taux d'outliers élevé (> 5%)")
    
    # 5. COHÉRENCE TEMPORELLE
    print(f"\n🔍 5. COHÉRENCE TEMPORELLE :")
    
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Vérifier fréquence
        time_diffs = df['timestamp'].diff()
        
        # Fréquence attendue : 1 heure
        expected_freq = pd.Timedelta(hours=1)
        
        irregular = (time_diffs != expected_freq).sum()
        
        if irregular <= 1:  # Première ligne a toujours NaN
            print(f"   ✅ Fréquence temporelle régulière (1 donnée/heure)")
        else:
            print(f"   ⚠️  {irregular-1} irrégularités temporelles détectées")
        
        # Vérifier duplicats de timestamp
        duplicates = df['timestamp'].duplicated().sum()
        
        if duplicates == 0:
            print(f"   ✅ Pas de timestamps dupliqués")
        else:
            print(f"   ⚠️  {duplicates} timestamps dupliqués")
    
    # 6. STATISTIQUES DESCRIPTIVES
    print(f"\n📊 6. STATISTIQUES POLLUANTS PRINCIPAUX :")
    
    for pollutant in ['PM2.5', 'PM10', 'NO2', 'O3']:
        if pollutant in df.columns:
            print(f"\n   {pollutant}:")
            print(f"      Min    : {df[pollutant].min():.2f}")
            print(f"      Max    : {df[pollutant].max():.2f}")
            print(f"      Moyenne: {df[pollutant].mean():.2f}")
            print(f"      Médiane: {df[pollutant].median():.2f}")
            print(f"      Écart-type: {df[pollutant].std():.2f}")
    
    # CONCLUSION
    print(f"\n{'='*70}")
    print(f"📋 CONCLUSION :")
    print(f"{'='*70}")
    
    issues = []
    
    if missing.sum() > 0:
        issues.append(f"⚠️  {missing.sum()} valeurs manquantes")
    
    if not all_clean:
        issues.append(f"⚠️  Valeurs polluants aberrantes détectées")
    
    if not all_meteo_clean:
        issues.append(f"⚠️  Valeurs météo aberrantes détectées")
    
    if total_outliers > len(df) * 0.05:
        issues.append(f"⚠️  Trop d'outliers (> 5%)")
    
    if len(issues) == 0:
        print(f"\n✅ DATASET DE HAUTE QUALITÉ !")
        print(f"   Toutes les vérifications sont passées.")
        print(f"   Prêt pour la modélisation ML.")
        return True
    else:
        print(f"\n⚠️  PROBLÈMES DÉTECTÉS :")
        for issue in issues:
            print(f"   {issue}")
        print(f"\n💡 Recommandation : Nettoyage supplémentaire conseillé")
        return False

# ============================================================================
# EXÉCUTION
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "🔍 " * 25)
    print("VÉRIFICATION QUALITÉ DES DONNÉES")
    print("🔍 " * 25 + "\n")
    
    # Vérifier les fichiers de features (prêts pour ML)
    cities = ['Bruxelles', 'Liège', 'Anvers']
    
    results = {}
    
    for city in cities:
        # Vérifier train
        train_file = f'data/features/{city.lower()}_train.csv'
        
        if os.path.exists(train_file):
            results[f'{city}_train'] = check_data_quality_detailed(train_file)
        
        # Vérifier test
        test_file = f'data/features/{city.lower()}_test.csv'
        
        if os.path.exists(test_file):
            results[f'{city}_test'] = check_data_quality_detailed(test_file)
    
    # Résumé final
    print(f"\n\n{'='*70}")
    print(f"📊 RÉSUMÉ GLOBAL")
    print(f"{'='*70}\n")
    
    clean_count = sum(1 for v in results.values() if v)
    total_count = len(results)
    
    print(f"Fichiers analysés : {total_count}")
    print(f"Datasets propres : {clean_count}")
    print(f"Datasets avec problèmes : {total_count - clean_count}")
    
    if clean_count == total_count:
        print(f"\n🎉 TOUS LES DATASETS SONT PROPRES !")
        print(f"   Vous pouvez procéder à la modélisation en toute confiance !")
    else:
        print(f"\n⚠️  Certains datasets nécessitent un nettoyage")
        print(f"   Exécutez le script de nettoyage avancé avant modélisation")
    
    print(f"\n{'='*70}\n")
