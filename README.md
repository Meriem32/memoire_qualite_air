# Prédiction de la Qualité de l'Air en Belgique — Mémoire de Master

> Système complet de prévision des concentrations de PM2.5 par apprentissage automatique (ARIMA, XGBoost, LSTM) pour trois villes belges : **Bruxelles**, **Anvers** et **Liège**.

---

## Table des matières

1. [Présentation du projet](#1-présentation-du-projet)
2. [Architecture du projet](#2-architecture-du-projet)
3. [Pipeline de données](#3-pipeline-de-données)
4. [Modèles de prédiction](#4-modèles-de-prédiction)
5. [Résultats et performances](#5-résultats-et-performances)
6. [Application web Streamlit](#6-application-web-streamlit)
7. [Analyse avancée](#7-analyse-avancée)
8. [Extension 2026](#8-extension-2026)
9. [Stack technique](#9-stack-technique)
10. [Installation et utilisation](#10-installation-et-utilisation)
11. [Structure détaillée des fichiers](#11-structure-détaillée-des-fichiers)

---

## 1. Présentation du projet

### Contexte

La pollution atmosphérique est l'un des risques environnementaux majeurs pour la santé publique. Les particules fines PM2.5 (diamètre < 2,5 µm) pénètrent profondément dans les poumons et sont associées à des maladies cardiovasculaires et respiratoires.

Ce mémoire propose un **système de prévision multicités et multi-horizons** de la concentration en PM2.5, en comparant trois familles de modèles :

| Famille | Modèle | Type |
|--------|--------|------|
| Statistique classique | ARIMA / SARIMA | Série temporelle univariée |
| Apprentissage automatique | XGBoost | Gradient boosting sur features ingénierées |
| Apprentissage profond | LSTM | Réseau de neurones récurrents |

### Objectifs scientifiques

- Évaluer la capacité des modèles ML/DL à surpasser les approches statistiques classiques pour la prévision de la qualité de l'air.
- Comparer les performances sur **trois horizons** : 1h, 6h et 24h.
- Quantifier l'impact des variables météorologiques et des features temporelles sur la précision.
- Interpréter les décisions du meilleur modèle via l'analyse SHAP.
- Déployer une interface conversationnelle accessible (AirBot).

### Périmètre géographique et temporel

- **Villes** : Bruxelles, Anvers, Liège (Belgique)
- **Données** : 2019 – 2026 (données horaires)
- **Polluant cible** : PM2.5 (µg/m³)
- **Polluants mesurés** : PM2.5, PM10, NO₂, O₃

---

## 2. Architecture du projet

```
memoire_qualite_air/
│
├── scripts/                        # Pipeline complet (24 scripts Python)
│   ├── 01_download_ircel.py        # Téléchargement données qualité de l'air
│   ├── 02_download_meteo.py        # Téléchargement données météo
│   ├── 03_fusion_data.py           # Fusion, exploration, visualisation
│   ├── 04_feature_engineering.py   # Ingénierie des features (100+ variables)
│   ├── 05_baseline_arima.py        # Modèle de référence ARIMA/SARIMA
│   ├── 06_xgboost.py               # Modèle XGBoost (gradient boosting)
│   ├── 07_lstm.py                  # Modèle LSTM (deep learning)
│   ├── 08_compare_models.py        # Comparaison des trois modèles
│   ├── 09_chatbot_moderne.py       # Application Streamlit (AirBot)
│   ├── 10_shap_explainability.py   # Interprétabilité SHAP
│   ├── 11_hyperparameter_tuning.py # Optimisation des hyperparamètres
│   ├── 12_advanced_validation.py   # Validation croisée temporelle avancée
│   ├── train_all_cities.py         # Entraînement multi-villes
│   ├── retrain_all_2026.py         # Ré-entraînement avec données 2026
│   ├── update_meteo_2026.py        # Extension données météo à 2026
│   ├── extend_pollution_2026.py    # Extension données pollution à 2026
│   ├── update_features_2026.py     # Régénération des features 2026
│   ├── calculate_mape.py           # Calcul de la métrique MAPE
│   ├── advanced_metrics_all_cities.py  # Métriques agrégées multicités
│   ├── check_data_quality.py       # Contrôle qualité des données
│   ├── generate_rapport.py         # Génération automatique de rapport
│   ├── download_ircel_real_data.py # Acquisition données IRCEL réelles
│   ├── download_real_data.py       # Acquisition données réelles
│   └── fix_xgboost_models.py       # Correction compatibilité modèles
│
├── data/
│   ├── raw/                        # Données brutes téléchargées (~52 MB)
│   ├── processed/                  # Données fusionnées et nettoyées (~243 MB)
│   └── features/                   # Jeux train/test avec features (~678 MB)
│
├── models/                         # Modèles entraînés (~20 MB)
│   ├── xgboost_{ville}_pm2.5_h{1,6,24}.pkl
│   └── lstm_{ville}_pm2.5_h{1,6,24}.h5
│
├── results/                        # Prédictions et métriques
├── figures/                        # Visualisations générées (~35 MB)
├── notebooks/                      # Notebooks Jupyter exploratoires
└── backup_synthétiques/            # Sauvegarde des résultats antérieurs
```

---

## 3. Pipeline de données

Le pipeline suit un flux séquentiel en 4 étapes, de la collecte brute à la construction des jeux d'entraînement.

### Étape 1 — Collecte des données de pollution (`01_download_ircel.py`)

- **Source** : API IRCEL-CELINE (réseau officiel belge de mesure de la qualité de l'air)
- **Polluants** : PM2.5, PM10, NO₂, O₃
- **Granularité** : horaire
- **Période** : 2019 – 2024 (≈ 43 800 observations par ville)
- **Sortie** : `data/raw/ircel_{ville}_2019-2024.csv`

### Étape 2 — Collecte des données météorologiques (`02_download_meteo.py`)

- **Source** : API Open-Meteo (gratuite, sans clé d'authentification)
- **Variables** :

| Variable | Unité |
|----------|-------|
| Température | °C |
| Humidité relative | % |
| Vitesse du vent | km/h |
| Direction du vent | degrés |
| Pression atmosphérique | hPa |
| Précipitations | mm |

- **Sortie** : `data/raw/meteo_{ville}_2019-2024.csv`

### Étape 3 — Fusion et exploration (`03_fusion_data.py`)

- Jointure temporelle des jeux IRCEL et météo sur l'horodatage.
- Création de **features temporelles de base** :
  - Année, mois, jour, heure, jour de la semaine
  - Saison (hiver/printemps/été/automne)
  - Indicateurs binaires : `is_weekend`, `is_rush_hour`, `is_covid_period`
- Génération de **visualisations exploratoires** :
  - Évolution temporelle des polluants (4 sous-graphiques par ville)
  - Impact du COVID-19 sur le NO₂ (réduction ~50 % en mars-juin 2020)
  - Matrices de corrélation entre toutes les variables
- **Sortie** : `data/processed/{ville}_complete_2019-2024.csv`

### Étape 4 — Ingénierie des features (`04_feature_engineering.py`)

C'est l'étape la plus critique pour les modèles ML. Elle génère plus de **100 variables explicatives** à partir des données brutes.

#### Features de décalage temporel (lags)
```
PM2.5 à t-1h, t-3h, t-6h, t-12h, t-24h
```

#### Features de statistiques glissantes (rolling)
```
Moyenne mobile sur 3h, 6h, 12h, 24h
Écart-type glissant sur 3h, 6h, 12h, 24h
```

#### Features cycliques (encodage sinus/cosinus)
```
sin(heure), cos(heure)       → évite la discontinuité 23h→0h
sin(mois), cos(mois)         → saisonnalité annuelle
sin(jour_de_l_année), cos(jour_de_l_année)
```

#### Features d'interaction
```
température × humidité       → effet combiné atmosphérique
composantes vectorielles du vent (sin/cos de la direction × vitesse)
température × rush_hour      → pic de pollution en heure de pointe
pluie × weekend
```

#### Features de différences
```
Δ PM2.5 = PM2.5(t) - PM2.5(t-1)    → variation horaire
% de variation par rapport à l'heure précédente
```

#### Découpage train / test
La séparation est **strictement chronologique** (pas de mélange aléatoire) :
- **Train** : 80 % des données les plus anciennes
- **Test** : 20 % des données les plus récentes

---

## 4. Modèles de prédiction

### 4.1 Modèle de référence — ARIMA/SARIMA (`05_baseline_arima.py`)

**ARIMA(2,1,2)** avec composante saisonnière SARIMA.

- Utilise uniquement la série temporelle PM2.5 (modèle univarié)
- Prévision récursive avec fenêtre glissante
- Fallback sur le modèle de persistance en cas d'échec
- **Limites** : ne prend pas en compte les variables météo ni les features ingénierées

### 4.2 XGBoost (`06_xgboost.py`)

**Gradient Boosting** sur l'ensemble des features ingénierées.

| Hyperparamètre | Valeur |
|---------------|--------|
| `n_estimators` | 100 (300 pour la version 2026) |
| `max_depth` | 6 |
| `learning_rate` | 0.1 (0.05 pour 2026) |
| `subsample` | 0.8 |

- Un modèle distinct est entraîné par combinaison (ville × horizon)
- Analyse de l'importance des features (Top 20)
- Sérialisation des modèles : `models/xgboost_{ville}_{polluant}_h{horizon}.pkl`

### 4.3 LSTM (`07_lstm.py`)

**Long Short-Term Memory** — réseau de neurones récurrents à mémoire longue.

| Paramètre | Valeur |
|-----------|--------|
| Longueur de séquence | 24h (entrée : les 24 heures précédentes) |
| Unités LSTM | 50 (64 pour 2026) |
| Couches LSTM | 2 |
| Dropout | 20 % |
| Epochs | 50 (60 pour 2026) |
| Batch size | 32 |
| Normalisation | StandardScaler |

- Early stopping sur la perte de validation
- Sauvegarde du meilleur modèle (checkpoint)
- Format : `models/lstm_{ville}_{polluant}_h{horizon}.h5`

### 4.4 Comparaison des modèles (`08_compare_models.py`)

- Charge les résultats des trois modèles
- Calcule RMSE, MAE, R² pour chaque modèle × ville × horizon
- Génère des visualisations comparatives :
  - Barres RMSE par horizon
  - Comparaison R²
  - Radar plots multi-métriques
- **Sortie** : `results/comparison_all_models.csv`

---

## 5. Résultats et performances

### Tableau de performances — Bruxelles, PM2.5

| Modèle | Horizon | RMSE (µg/m³) | MAE (µg/m³) | R² |
|--------|---------|-------------|------------|-----|
| ARIMA | 1h | 12.04 | 5.24 | -3.35 |
| ARIMA | 6h | 12.76 | 5.25 | -3.90 |
| ARIMA | 24h | 14.44 | 5.25 | -5.27 |
| **XGBoost** | **1h** | **2.56** | **2.05** | **0.74** |
| **XGBoost** | **6h** | **2.56** | **2.04** | **0.74** |
| **XGBoost** | **24h** | **2.56** | **2.04** | **0.74** |
| LSTM | 1h | 2.65 | 2.11 | 0.72 |
| LSTM | 6h | 2.67 | 2.13 | 0.72 |
| LSTM | 24h | 2.65 | 2.11 | 0.72 |

> **XGBoost est le meilleur modèle** avec un R² de 0.74 et un RMSE de 2.56 µg/m³, stable sur tous les horizons.

### Enseignements clés

1. **ARIMA échoue** (R² négatif) : un modèle univarié ne peut capturer la complexité des dynamiques de pollution multivariées. Il est même moins bon qu'un modèle naïf de persistance.

2. **XGBoost domine** grâce aux features ingénierées (lags, rolling stats, features cycliques). Il surpasse ARIMA d'un facteur 5 à 10 en RMSE.

3. **LSTM très compétitif** : seulement 0.02 en R² derrière XGBoost. Mieux adapté à la capture des dépendances temporelles à long terme mais plus coûteux en temps d'entraînement.

4. **Stabilité inter-horizons** : XGBoost maintient des performances quasi identiques sur 1h, 6h et 24h, grâce aux features de lags et rolling.

5. **Impact COVID-19** : réduction de ~50 % du NO₂ pendant le confinement (mars–juin 2020), visible dans les données et dans les features `is_covid_period`.

---

## 6. Application web Streamlit (`09_chatbot_moderne.py`)

**AirBot** est une interface conversationnelle de prédiction de la qualité de l'air.

### Fonctionnalités

- Thème sombre/bleu moderne
- Chat interactif : l'utilisateur saisit une ville et un horizon, AirBot retourne la prédiction
- Visualisations interactives avec **Plotly** (historique des concentrations)
- Cartes de métriques (RMSE, R², tendance)
- Chargement automatique des modèles XGBoost entraînés

### Lancement

```bash
streamlit run scripts/09_chatbot_moderne.py
```

L'application s'ouvre sur `http://localhost:8501`.

---

## 7. Analyse avancée

### Interprétabilité SHAP (`10_shap_explainability.py`)

**SHAP (SHapley Additive exPlanations)** permet de comprendre *pourquoi* le modèle prédit une valeur donnée.

> **Note** : le script est implémenté mais n'a pas encore été exécuté (aucun graphique de sortie généré). Il nécessite `pip install shap` avant de tourner.

Le script est conçu pour générer :
- **Summary plot** : distribution de l'impact de chaque feature sur les prédictions
- **Bar plot** : classement global des features les plus importantes (Top 20)
- **Waterfall plots** : explication d'une prédiction individuelle (3 exemples)
- **Dependence plots** : relation entre une feature et son impact SHAP (Top 3 features)
- **Analyse COVID** : impact de la variable `is_covid_period` sur les prédictions (horizon 24h)

Pour exécuter l'analyse :
```bash
pip install shap
python scripts/10_shap_explainability.py
```

### Optimisation des hyperparamètres (`11_hyperparameter_tuning.py`)

- **GridSearchCV** et **RandomizedSearchCV** sur XGBoost
- Validation croisée temporelle (`TimeSeriesSplit`) — respecte l'ordre chronologique
- Grille de paramètres explorée : `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`
- Sauvegarde des meilleurs paramètres
- Visualisation avant/après optimisation

### Validation avancée (`12_advanced_validation.py`)

- **TimeSeriesSplit** : 5 folds chronologiques (pas de fuite d'information du futur)
- Métriques étendues :
  - **MAPE** : Mean Absolute Percentage Error
  - **Direction Accuracy** : % de bonnes prévisions de la tendance (hausse/baisse)
  - **Intervalles de confiance** à 95 %
- Analyse des résidus et distributions des erreurs
- Courbes d'intervalles de prédiction

---

## 8. Extension 2026

Les scripts suivants étendent le pipeline jusqu'en 2026 pour inclure les données les plus récentes.

| Script | Rôle |
|--------|------|
| `update_meteo_2026.py` | Télécharge les données météo jusqu'à 2026 |
| `extend_pollution_2026.py` | Étend les mesures de pollution à 2026 |
| `update_features_2026.py` | Régénère les features sur 2019–2026 |
| `retrain_all_2026.py` | Ré-entraîne les modèles avec 7 ans de données |

Le ré-entraînement 2026 utilise des configurations améliorées :
- XGBoost : 300 arbres, `learning_rate=0.05`
- LSTM : 64 unités, 60 epochs
- ARIMA : fenêtre glissante de 1500 points

---

## 9. Stack technique

### Données et traitement

| Bibliothèque | Usage |
|-------------|-------|
| `pandas` | Manipulation des séries temporelles |
| `numpy` | Calculs numériques |
| `scikit-learn` | Scaling, split, métriques, cross-validation |

### Modélisation

| Bibliothèque | Usage |
|-------------|-------|
| `xgboost` | Gradient boosting |
| `tensorflow` / `keras` | LSTM (réseaux récurrents) |
| `statsmodels` | ARIMA / SARIMA |

### Visualisation et web

| Bibliothèque | Usage |
|-------------|-------|
| `matplotlib` | Graphiques statiques |
| `seaborn` | Heatmaps, distributions |
| `plotly` | Graphiques interactifs (web app) |
| `streamlit` | Interface web conversationnelle |
| `shap` | Interprétabilité des modèles |

---

## 10. Installation et utilisation

### Prérequis

- Python 3.8+
- pip

### Installation

```bash
git clone <url-du-repo>
cd memoire_qualite_air
pip install pandas numpy scikit-learn xgboost tensorflow statsmodels matplotlib seaborn plotly streamlit shap
```

### Exécution du pipeline complet

```bash
# 1. Téléchargement des données
python scripts/01_download_ircel.py
python scripts/02_download_meteo.py

# 2. Fusion et exploration
python scripts/03_fusion_data.py

# 3. Ingénierie des features
python scripts/04_feature_engineering.py

# 4. Entraînement des modèles
python scripts/05_baseline_arima.py
python scripts/06_xgboost.py
python scripts/07_lstm.py

# 5. Comparaison
python scripts/08_compare_models.py

# 6. Analyse avancée
python scripts/10_shap_explainability.py
python scripts/11_hyperparameter_tuning.py
python scripts/12_advanced_validation.py

# 7. Application web
streamlit run scripts/09_chatbot_moderne.py
```

### Entraînement toutes villes

```bash
python scripts/train_all_cities.py
```

---

## 11. Structure détaillée des fichiers

### Données brutes (`data/raw/`)

```
ircel_bruxelles_2019-2024.csv      PM2.5, PM10, NO₂, O₃ — horaire
ircel_anvers_2019-2024.csv
ircel_liège_2019-2024.csv
meteo_bruxelles_2019-2024.csv      Température, humidité, vent, pression, précipitations
meteo_anvers_2019-2024.csv
meteo_liège_2019-2024.csv
```

### Données traitées (`data/processed/`)

```
{ville}_complete_2019-2024.csv     Fusion IRCEL + météo + features temporelles de base
{ville}_complete_2019-2026.csv     Version étendue
```

### Features (`data/features/`)

```
{ville}_features_2019-2024.csv    Dataset complet avec 100+ features
{ville}_train.csv                  80% chronologiquement premiers
{ville}_test.csv                   20% chronologiquement derniers
```

### Modèles (`models/`)

```
xgboost_{ville}_pm2.5_h1.pkl      Modèle XGBoost horizon 1h
xgboost_{ville}_pm2.5_h6.pkl      Modèle XGBoost horizon 6h
xgboost_{ville}_pm2.5_h24.pkl     Modèle XGBoost horizon 24h
lstm_{ville}_pm2.5_h1.h5          Modèle LSTM horizon 1h
lstm_{ville}_pm2.5_h6.h5          Modèle LSTM horizon 6h
lstm_{ville}_pm2.5_h24.h5         Modèle LSTM horizon 24h
```

> Villes disponibles : `bruxelles`, `anvers`, `liege`

### Résultats (`results/`)

```
results_arima_{ville}_pm2.5.csv        Prédictions ARIMA + métriques
results_xgboost_{ville}_pm2.5.csv      Prédictions XGBoost + métriques
results_lstm_{ville}_pm2.5.csv         Prédictions LSTM + métriques
comparison_all_models.csv              Tableau comparatif des trois modèles
advanced_metrics_{ville}_pm2.5.csv     Métriques avancées (MAPE, direction accuracy)
comparison_3cities.csv                 Comparaison multicités
metrics_final_2026.csv                 Métriques finales sur données 2026
```

### Figures (`figures/`)

```
{ville}_polluants_evolution.png        Évolution temporelle PM2.5, PM10, NO₂, O₃
{ville}_covid_impact.png               Impact COVID sur le NO₂
{ville}_correlations.png               Matrice de corrélation complète
{ville}_feature_correlations.png       Top 20 features corrélées avec PM2.5
{ville}_arima_pm2.5_h{horizon}.png     Prédictions ARIMA
{ville}_xgboost_pm2.5_h{horizon}_test.png   Prédictions XGBoost
{ville}_xgboost_importance_h{horizon}.png   Importance des features XGBoost
{ville}_lstm_pm2.5_h{horizon}_test.png      Prédictions LSTM
{ville}_lstm_training_h{horizon}.png         Courbes d'entraînement LSTM
comparison_rmse_{ville}.png            Comparaison RMSE des modèles
comparison_r2_{ville}.png              Comparaison R² des modèles
comparison_radar_{ville}.png           Radar chart multi-métriques
{ville}_error_analysis_h{horizon}.png  Distribution des erreurs
{ville}_prediction_intervals_h{horizon}.png  Intervalles de confiance
{ville}_optimization_comparison.png    Avant/après optimisation hyperparamètres
{ville}_cv_results.png                 Résultats de la validation croisée
```

---

## Auteur

**Meriem BOUREDJIOUA**
Mémoire de Master — Qualité de l'Air
Données : 2019 – 2026 | Villes : Bruxelles, Anvers, Liège | Polluant : PM2.5
