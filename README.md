# 🎧 Prédiction du désabonnement client (Churn) — KKBOX

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Manipulation-150458.svg)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E.svg)](https://scikit-learn.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-Data%20Viz-4c72b0.svg)](https://seaborn.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Data%20Viz-3F4F75.svg)](https://plotly.com/python/)

## 📋 Contexte & Problématique

Sur le marché du streaming musical par abonnement, la fidélisation des utilisateurs constitue un enjeu stratégique pour la pérennité des revenus.

L'objectif de ce projet est d'analyser le comportement de **970 960 abonnés** de la plateforme **KKBOX** afin d'identifier les facteurs associés au désabonnement (`is_churn`) et de construire un modèle prédictif permettant de détecter les profils à risque avant leur départ.

Cette étude s'inscrit dans une démarche de Data Science appliquée à l'optimisation des stratégies de rétention client.

---

## 🗂️ Architecture des données

Les données proviennent du challenge historique *WSDM – KKBOX's Churn Prediction Challenge*, disponible sur Kaggle.

L'analyse repose sur un historique transactionnel de **décembre 2016 à février 2017**, afin de prédire le non-renouvellement des abonnements de la cohorte de mars 2017.

| Table | Rôle | Volume / Détails |
| :--- | :--- | :--- |
| **`train_v2.csv`** | Table cible | 970 960 abonnés uniques — 8,99 % de désabonnements |
| **`members_v3.csv`** | Profil démographique | 6 769 473 membres — âge, genre, ville et canal d'inscription |
| **`transactions.csv` + `transactions_v2.csv`** | Historique transactionnel | Consolidation des paiements et couverture de 97,46 % des abonnés étudiés |

Les tables sont reliées à partir de l'identifiant client anonymisé `msno`.

---

## 🛠️ Méthodologie & Pipeline Data Science

### 01. Assemblage & Agrégation transactionnelle

- Lecture par blocs (`chunksize`) des fichiers volumineux afin d'optimiser l'utilisation de la mémoire.
- Concaténation des deux fichiers de transactions et traitement des doublons exacts.
- Filtrage temporel des transactions antérieures au 1er mars 2017 afin de limiter les risques de fuite de données (*Data Leakage*).
- Agrégation par client (`groupby("msno")`) pour calculer le nombre de transactions, le montant total payé, l'activation du renouvellement automatique et le nombre d'annulations.
- Fusion relationnelle des tables (`LEFT JOIN`) permettant de conserver l'intégralité des 970 960 abonnés.

### 02. Nettoyage & Feature Engineering

- Traitement des âges aberrants (`< 10` ou `> 90` ans).
- Imputation de l'âge et de l'ancienneté par les médianes calculées sur le jeu d'entraînement.
- Calcul de l'ancienneté de l'abonné en jours (`anciennete_jours`).
- Création d'indicateurs binaires de valeurs manquantes (`historique_manquant`, `age_manquant`, `profil_manquant`, `anciennete_manquante`).
- Traitement des catégories inconnues et encodage *One-Hot* des variables catégorielles (`pd.get_dummies`).

Cette préparation permet d'obtenir **41 variables explicatives** exploitables par le modèle.

### 03. Préparation & Modélisation

Séparation stratifiée des données en deux échantillons.

| Échantillon | Proportion | Nombre d'abonnés |
| :--- | :---: | ---: |
| Entraînement (Train) | 80 % | 776 768 |
| Évaluation (Test) | 20 % | 194 192 |

Entraînement d'un **Random Forest Classifier** avec les hyperparamètres suivants.

- `n_estimators=50`
- `max_depth=12`
- `min_samples_leaf=50`
- `class_weight="balanced"`
- `random_state=42`
- `n_jobs=2`

La pondération des classes permet de tenir compte du déséquilibre entre les désabonnements (9 %) et les renouvellements (91 %).

Le modèle est comparé à un modèle de référence (`DummyClassifier`).

---

## 📊 Enseignements clés & Visualisations

### 1. Renouvellement automatique et fidélisation

Les abonnés ayant activé le renouvellement automatique au moins une fois durant la période étudiée présentent un taux de désabonnement de **4,49 %**, contre **31,68 %** pour ceux sans activation observée, soit un taux environ **7,05 fois supérieur**.

Les abonnés sans historique transactionnel récent présentent également un taux de désabonnement particulièrement élevé de **81,86 %**.

![Taux de désabonnement selon le renouvellement automatique](images/01_churn_renouvellement.png)

### 2. Historique des annulations et risque de désabonnement

Les abonnés ayant enregistré au moins une annulation durant les trois mois étudiés présentent un taux de désabonnement de **22,76 %**, contre **6,41 %** pour ceux sans annulation observée.

Le taux de désabonnement est ainsi **3,55 fois supérieur** chez les clients ayant précédemment annulé une transaction.

![Taux de churn selon les annulations historiques](images/02_churn_annulations.png)

### 3. Variables les plus importantes — Feature Importance

Les variables transactionnelles occupent les premières places dans le classement des caractéristiques utilisées par le Random Forest.

- Renouvellement automatique (`renouvellement_auto`)
- Montant total payé (`montant_total`)
- Nombre de transactions (`nombre_transactions`)
- Nombre d'annulations (`nombre_annulations`)
- Absence d'historique transactionnel (`historique_manquant`)

Les trois premières variables représentent environ **68 % de l'importance totale des variables du modèle**, selon la mesure d'importance par réduction d'impureté.

Ces résultats mettent en évidence des associations prédictives entre les comportements transactionnels et le désabonnement.

![Top 10 des variables les plus importantes](images/04_importance_variables.png)

---

## 🎯 Évaluation du modèle

### Performances sur le jeu de test

Le modèle est évalué sur un échantillon de 194 192 abonnés, contenant 17 466 désabonnements réels.

| Métrique | DummyClassifier | Random Forest |
| :--- | ---: | ---: |
| Accuracy | 91,01 % | 86,41 % |
| Precision (Churn) | 0 % | 36,47 % |
| Recall (Churn) | 0 % | **68,92 %** |
| F1-score (Churn) | 0 % | **47,70 %** |
| ROC-AUC | 0,5000 | **0,8498** |
| Average Precision | 0,0899 | **0,5458** |

Malgré une accuracy inférieure au modèle de référence, le Random Forest permet de détecter près de **7 désabonnements sur 10**.

Le Recall constitue ainsi une métrique particulièrement pertinente dans le cadre d'une stratégie de rétention client.

### Matrice de confusion

| Indicateur | Nombre de clients |
| :--- | ---: |
| Vrais positifs — désabonnements détectés | 12 037 |
| Vrais négatifs — renouvellements correctement identifiés | 155 756 |
| Faux positifs | 20 970 |
| Faux négatifs | 5 429 |

![Matrice de confusion Random Forest](images/03_matrice_confusion.png)

### Impact métier potentiel

En ciblant les **33 007 abonnés** identifiés à risque, soit environ **17 % du jeu de test**, le modèle permet de détecter **68,92 % des désabonnements observés**.

Le groupe ciblé présente un taux de désabonnement **4,05 fois supérieur** à celui de la population totale du jeu de test.

Cette approche permettrait de concentrer les ressources marketing sur les clients présentant un risque de départ plus élevé.

---

## 💡 Recommandations métier

1. **Encourager le renouvellement automatique**

   Tester des offres incitatives auprès des abonnés utilisant un paiement manuel, avec leur consentement, afin d'évaluer leur impact sur la fidélisation.

2. **Déployer des campagnes de rétention ciblées**

   Prioriser les abonnés identifiés à risque par le modèle et adapter les offres commerciales selon leur profil.

3. **Surveiller les signaux de désengagement**

   Mettre en place un suivi des annulations historiques, des variations de paiement et de l'absence d'activité transactionnelle récente.

4. **Optimiser le ciblage marketing**

   Ajuster le seuil de classification en fonction du budget disponible, du coût des offres et du coût associé aux désabonnements non détectés.

---

## 🔍 Limites & Perspectives

- **Validation temporelle :** le modèle a été évalué sur une séparation stratifiée d'une seule cohorte historique. Une validation sur une période indépendante reste nécessaire pour mesurer sa capacité de généralisation.
- **Disponibilité des données :** la disponibilité de certaines informations démographiques à la date de prédiction reste à confirmer.
- **Enrichissement des données :** intégrer les habitudes d'écoute des abonnés pour compléter les variables transactionnelles.
- **Optimisation du modèle :** comparer le Random Forest à d'autres algorithmes de classification, optimiser le seuil de décision et calibrer les probabilités.
- **Impact métier :** mesurer l'efficacité et la rentabilité des campagnes de rétention à l'aide de tests A/B.
- **Interprétation :** les associations observées et l'importance des variables ne permettent pas, à elles seules, d'établir une relation de causalité.

---

## 📁 Structure du dépôt

```text
kkbox-churn-prediction/
├── Notebooks/
│   └── 01_exploration_churn.ipynb
├── images/
│   ├── 01_churn_renouvellement.png
│   ├── 01_churn_renouvellement.html
│   ├── 02_churn_annulations.png
│   ├── 02_churn_annulations.html
│   ├── 03_matrice_confusion.png
│   ├── 03_matrice_confusion.html
│   ├── 04_importance_variables.png
│   └── 04_importance_variables.html
├── .gitignore
└── README.md
```

Les visualisations statiques sont réalisées avec Matplotlib et Seaborn. Les graphiques interactifs sont développés avec Plotly et exportés au format HTML.

---

## 📚 Source des données

[WSDM – KKBOX's Churn Prediction Challenge — Kaggle](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data)

Les données individuelles ne sont pas redistribuées dans ce dépôt.

---

**Astan Diallo**

Projet personnel | Data Science & Machine Learning
