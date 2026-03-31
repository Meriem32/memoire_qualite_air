"""
SCRIPT : FIX XGBOOST MODELS POUR SHAP
Auteur : Assistant IA
Date : Février 2025
Description : Corrige les modèles XGBoost pour compatibilité SHAP
"""

import pickle
import os
from xgboost import XGBRegressor
import pandas as pd

CITY = 'Bruxelles'
POLLUTANT = 'PM2.5'
HORIZONS = [1, 6, 24]

print("\n🔧 CORRECTION DES MODÈLES XGBOOST POUR SHAP")
print("="*70)

for horizon in HORIZONS:
    print(f"\n📊 Correction modèle H{horizon}...")
    
    # Charger ancien modèle
    model_file = f'models/xgboost_{CITY.lower()}_{POLLUTANT.lower()}_h{horizon}.pkl'
    
    if not os.path.exists(model_file):
        print(f"   ❌ Modèle introuvable : {model_file}")
        continue
    
    with open(model_file, 'rb') as f:
        old_model = pickle.load(f)
    
    # Extraire les paramètres
    params = old_model.get_params()
    
    # Créer nouveau modèle avec base_score fixe
    params['base_score'] = 0.5
    new_model = XGBRegressor(**params)
    
    # Charger données pour ré-entraîner
    train_file = f'data/features/{CITY.lower()}_train.csv'
    train = pd.read_csv(train_file)
    
    # Préparer données
    exclude_cols = ['timestamp', 'PM2.5', 'PM10', 'NO2', 'O3']
    feature_cols = [col for col in train.columns if col not in exclude_cols]
    
    X_train = train[feature_cols].iloc[:-horizon]
    y_train = train[POLLUTANT].shift(-horizon).iloc[:-horizon]
    
    print(f"   ⏳ Ré-entraînement...")
    new_model.fit(X_train, y_train, verbose=False)
    
    # Sauvegarder
    with open(model_file, 'wb') as f:
        pickle.dump(new_model, f)
    
    print(f"   ✅ Modèle corrigé et sauvegardé")

print("\n" + "="*70)
print("✅ TOUS LES MODÈLES ONT ÉTÉ CORRIGÉS !")
print("="*70)
print("\nVous pouvez maintenant relancer :")
print("   python scripts\\10_shap_explainability.py\n")
