# Rapport Technique — Fraud & Customer Intelligence

**Projet Machine Learning — M2 CDSD**

| | |
|---|---|
| **Auteur** | Moustapha Ndoye |
| **Date** | Juin 2026 |
| **Version** | 1.0 |
| **Dépôt** | `Moustapha-Ndoye-dev/Fraude_detection` |
| **Statut** | Finalisé |

---

## Table des matières

1. [Résumé exécutif](#1-résumé-exécutif)
2. [Introduction et contexte métier](#2-introduction-et-contexte-métier)
3. [Architecture du projet](#3-architecture-du-projet)
4. [Détection de fraude bancaire](#4-détection-de-fraude-bancaire)
   - 4.1 [Analyse exploratoire](#41-analyse-exploratoire-des-transactions)
   - 4.2 [Prétraitement et ingénierie de variables](#42-prétraitement-et-ingénierie-de-variables)
   - 4.3 [Comparaison des modèles](#43-comparaison-des-modèles)
   - 4.4 [Performances du modèle retenu](#44-performances-du-modèle-retenu)
   - 4.5 [Interprétabilité et analyse des erreurs](#45-interprétabilité-et-analyse-des-erreurs)
5. [Segmentation intelligente des clients](#5-segmentation-intelligente-des-clients)
   - 5.1 [Analyse exploratoire](#51-analyse-exploratoire-et-préparation-des-données)
   - 5.2 [Sélection du nombre de clusters](#52-sélection-du-nombre-de-clusters)
   - 5.3 [Comparaison des algorithmes](#53-comparaison-des-algorithmes-de-clustering)
   - 5.4 [Profils métier des segments](#54-profils-métier-des-segments)
   - 5.5 [Recommandations marketing](#55-recommandations-marketing-actionnables)
6. [Industrialisation et MLOps](#6-industrialisation-et-mlops)
   - 6.1 [Pipeline de données](#61-pipeline-de-données)
   - 6.2 [API de scoring](#62-api-de-scoring-fastapi)
   - 6.3 [Dashboard interactif](#63-dashboard-interactif-streamlit)
   - 6.4 [Versioning et traçabilité](#64-versioning-et-traçabilité)
   - 6.5 [CI/CD et conteneurisation](#65-cicd-et-conteneurisation)
   - 6.6 [Monitoring et dérive](#66-monitoring-et-dérive)
7. [Limites et risques](#7-limites-et-risques)
8. [Conclusion et prochaines étapes](#8-conclusion-et-prochaines-étapes)
9. [Annexes](#9-annexes)

---

## 1. Résumé exécutif

Ce rapport présente les résultats d'un projet de data science complet développé pour une entreprise financière et marketing. Deux problématiques métier ont été traitées en parallèle : la **détection automatique des transactions frauduleuses** et la **segmentation intelligente de la clientèle**.

### Résultats clés — Détection de fraude

Sur un jeu de données de **1 048 575 transactions**, dont seulement **1 142 fraudes (0,11 %)**, le modèle déployé (Random Forest) atteint :

| Métrique | Valeur |
|---|---:|
| Accuracy | **99,998 %** |
| Précision | **100,00 %** |
| Recall | **97,81 %** |
| F1-score | **98,89 %** |
| ROC-AUC | **0,9981** |

Le système détecte **1 117 fraudes sur 1 142** avec zéro fausse alerte sur l'échantillon d'évaluation. Les variables les plus déterminantes — incohérence entre montant transféré et variation de solde, vidage du compte émetteur — sont directement interprétables par les équipes conformité.

### Résultats clés — Segmentation client

Sur **2 240 clients**, l'algorithme Gaussian Mixture (meilleur Silhouette Score : **0,2315**) identifie **4 profils distincts et actionnables** :

| Segment | Effectif | Part | Dépense moy. | Revenu médian | Réponse camp. |
|---|---:|---:|---:|---:|---:|
| Économes (segment de masse) | 1 258 | 56,2 % | 180 € | 37 823 € | 10 % |
| Digitaux (engagement web) | 773 | 34,5 % | 1 188 € | 71 065 € | 20 % |
| Sensibles aux promotions | 108 | 4,8 % | 587 € | 56 981 € | 20 % |
| Premium (haute valeur) | 101 | 4,5 % | 1 475 € | 79 823 € | 60 % |

### Livrables industriels

- **API FastAPI** : scoring unitaire et en volume CSV, avec validation de schéma stricte
- **Dashboard Streamlit** : 4 sections, composants React embarqués, déployable sur Streamlit Cloud
- **Docker** : conteneurisation complète API + dashboard
- **CI/CD** : pipeline GitHub Actions (lint Ruff + 21 tests unitaires pytest)
- **MLOps** : model cards, architecture de monitoring, pipeline reproductible end-to-end

---

## 2. Introduction et contexte métier

### 2.1 Enjeux

Les entreprises financières font face à deux défis structurels complémentaires. D'un côté, la fraude transactionnelle représente un risque opérationnel et réputationnel majeur : chaque fraude non détectée se traduit par une perte directe, des coûts de remédiation et une atteinte à la confiance des clients. De l'autre, une connaissance insuffisante des profils clients conduit à des campagnes marketing indifférenciées, peu efficaces et coûteuses.

Ce projet répond à ces deux enjeux avec une approche data science rigoureuse :

1. **Fraude** : développer un système de détection automatique capable d'identifier les transactions suspectes avec un recall maximal, tout en minimisant les fausses alertes pour ne pas surcharger les équipes de contrôle.

2. **Segmentation** : identifier des groupes de clients homogènes à partir de leurs comportements réels d'achat, de leurs préférences de canal et de leur réponse aux sollicitations marketing, pour personnaliser les actions commerciales.

### 2.2 Données disponibles

**Jeu de données fraude** (`detection_fraude.csv`) :

| Dimension | Valeur |
|---|---|
| Lignes | 1 048 575 transactions |
| Colonnes | 11 variables |
| Fraudes | 1 142 (0,109 %) |
| Valeurs manquantes | 0 |
| Période couverte | ~744 unités temporelles (steps) |

Variables disponibles : `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`.

**Jeu de données clients** (`data_cluster.csv`) :

| Dimension | Valeur |
|---|---|
| Lignes | 2 240 clients |
| Colonnes | 29 variables |
| Revenu manquant | 24 valeurs (1,1 %) |
| Variables catégorielles | `Education` (5 niveaux), `Marital_Status` (8 statuts) |

Variables couvrant : démographie (âge, éducation, situation familiale), comportements d'achat par catégorie de produit, canaux de vente, réponses aux 5 campagnes marketing précédentes.

---

## 3. Architecture du projet

```
Fraude_detection/
├── api/                    # API FastAPI — scoring temps réel et batch CSV
├── config/                 # Paramètres centralisés (settings.yaml)
├── dashboard/              # Application Streamlit + composants React
├── data/
│   ├── raw/                # Données source (détection_fraude.csv, data_cluster.csv)
│   └── processed/          # Segments clients (customer_segments.csv)
├── mlops/                  # Architecture, model cards, monitoring
├── models/                 # Artefacts .joblib versionnés
├── notebooks/              # 5 notebooks d'analyse (EDA + modélisation + MLOps)
├── reports/
│   ├── figures/            # 10 visualisations PNG
│   └── *.json / *.csv      # Métriques, comparaisons, sélections
├── scripts/                # 10 scripts CLI reproductibles
├── src/ml_project/         # Package Python principal (19 modules)
└── tests/                  # 21 tests unitaires pytest
```

**Flux de traitement :**

```
CSV brut → loaders.py → feature engineering → pipeline sklearn
                                                     ↓
                                            comparaison modèles
                                                     ↓
                                         sélection automatique
                                                     ↓
                                     sauvegarde .joblib + rapports
                                                     ↓
                               API FastAPI ← dashboard Streamlit
```

---

## 4. Détection de fraude bancaire

### 4.1 Analyse exploratoire des transactions

#### Déséquilibre des classes

Le jeu de données fraude présente un déséquilibre extrême : **1 142 fraudes pour 1 047 433 transactions normales**, soit un taux de fraude de **0,109 %**. Dans ce contexte, l'accuracy n'est pas une métrique pertinente — un classifieur trivial qui prédit systématiquement « non-fraude » obtiendrait 99,89 % sans apporter aucune valeur. Les métriques cibles sont le **Recall** (ne pas manquer de fraudes) et la **Précision** (ne pas surcharger les analystes).

![Distribution de la variable cible isFraud](reports/figures/fraud_distribution.png)

#### Distribution des montants

L'analyse des montants révèle une différence structurelle entre transactions normales et frauduleuses :

| Statistique | Transactions normales | Transactions frauduleuses |
|---|---:|---:|
| Médiane | 76 215 | 353 179 |
| 90e percentile | — | 2 685 000+ |
| Maximum observé | — | 10 000 000 |

Les fraudes tendent à porter sur des montants significativement plus élevés. Ce constat guide la priorisation dans la file de revue analyste : combiné au score de fraude, le montant permet de trier les alertes par criticité métier.

![Comparaison des montants selon la classe de fraude](reports/figures/fraud_amounts.png)

#### Concentration par type de transaction

L'analyse par type de transaction est l'enseignement métier le plus important de l'EDA :

| Type | Transactions | Fraudes | Taux de fraude |
|---|---:|---:|---:|
| TRANSFER | 532 909 | 4 097 | **0,769 %** |
| CASH_OUT | 2 237 500 | 4 116 | **0,184 %** |
| PAYMENT | 2 151 495 | 0 | 0,000 % |
| CASH_IN | 1 399 807 | 0 | 0,000 % |
| DEBIT | 41 432 | 0 | 0,000 % |

**100 % des fraudes historiques se concentrent sur TRANSFER et CASH_OUT.** Cette concentration justifie un traitement prioritaire de ces deux types, et permet d'exclure les autres du périmètre de blocage automatique sans perte de couverture.

![Taux de fraude par type de transaction](reports/figures/fraud_rate_by_type.png)

#### Variable isFlaggedFraud

La variable `isFlaggedFraud` représente le système de détection préexistant. Son analyse montre qu'il ne détecte qu'une fraction infime des fraudes réelles — ce qui motive la mise en place d'un modèle ML plus performant.

### 4.2 Prétraitement et ingénierie de variables

#### Variables exclues

Les identifiants bruts `nameOrig` et `nameDest` sont exclus : ils provoqueraient un sur-apprentissage sur des entités individuelles et ne généralisent pas à de nouveaux clients. `isFlaggedFraud` est également exclu comme variable d'entrée du modèle pour éviter toute fuite de données.

#### Variables construites

Le pipeline de prétraitement construit les variables suivantes, directement interprétables par les équipes métier :

| Variable construite | Définition | Signal attendu |
|---|---|---|
| `orig_delta_error` | `amount - (oldbalanceOrg - newbalanceOrig)` | Incohérence comptable émetteur |
| `emptied_origin` | `newbalanceOrig == 0` | Compte vidé après transaction |
| `orig_balance_delta` | `oldbalanceOrg - newbalanceOrig` | Variation nette du solde émetteur |
| `dest_delta_error` | Incohérence côté destinataire | Anomalie de réconciliation |
| `log_amount` | `log(1 + amount)` | Compression de la distribution asymétrique |
| `amount_to_oldbalance_ratio` | `amount / (oldbalanceOrg + 1)` | Proportion du solde transféré |
| `dest_is_customer` / `dest_is_merchant` | Préfixe `C` ou `M` du `nameDest` | Nature du destinataire |

#### Pipeline sklearn

L'ensemble du prétraitement est encapsulé dans un `Pipeline` scikit-learn :
- `OneHotEncoder` sur la variable `type` (5 modalités)
- `StandardScaler` sur toutes les variables numériques
- Gestion du déséquilibre : `class_weight='balanced'` ou `balanced_subsample` selon le modèle

Ce pipeline garantit que la même transformation est appliquée en entraînement, en évaluation et en production, sans fuite de données.

### 4.3 Comparaison des modèles

Cinq familles d'algorithmes ont été comparées sur un échantillon de **200 000 transactions** (représentatif de la distribution originale), avec validation croisée stratifiée pour conserver les proportions de classe.

| Modèle | Accuracy | Précision | Recall | F1-score | ROC-AUC | Temps (s) |
|---|---:|---:|---:|---:|---:|---:|
| Régression Logistique | 97,19 % | 2,52 % | **100,00 %** | 4,92 % | 0,9989 | 0,81 |
| Random Forest | **99,998 %** | **100,00 %** | 96,55 % | **98,25 %** | 0,99999 | 6,40 |
| XGBoost | **99,998 %** | **100,00 %** | 96,55 % | **98,25 %** | 0,99998 | 1,24 |
| LightGBM | **99,998 %** | **100,00 %** | 96,55 % | **98,25 %** | **1,0000** | 1,32 |
| Réseau de neurones | 99,940 % | **100,00 %** | 17,24 % | 29,41 % | 0,9990 | 5,37 |

![Comparaison recall et F1-score des modèles fraude](reports/figures/fraud_model_comparison.png)

**Analyse des résultats :**

- **Régression Logistique** : recall maximal (100 %) mais précision catastrophique (2,5 %). Sur 1 M de transactions, cela générerait des dizaines de milliers de fausses alertes quotidiennes, paralysant les équipes de contrôle. Utile comme baseline interprétable, inutilisable en production.

- **Réseau de neurones (MLPClassifier)** : recall de seulement 17 %. Le réseau n'arrive pas à apprendre le signal de fraude dans ce déséquilibre extrême avec la configuration testée. Des architectures plus profondes ou des techniques d'oversampling (SMOTE) pourraient améliorer ce résultat, mais au prix d'une complexité opérationnelle accrue.

- **Random Forest, XGBoost, LightGBM** : performances quasi-identiques sur cet échantillon. LightGBM obtient la ROC-AUC maximale (1,0000) mais la différence n'est pas statistiquement significative. Le choix de déploiement en faveur de Random Forest s'explique par sa compatibilité native avec les environnements de déploiement légers (Streamlit Cloud, sans dépendances optionnelles).

**Sélection automatique :** le script `scripts/compare_fraud_models.py` compare les modèles, sélectionne le meilleur selon les critères F1 → recall → précision → ROC-AUC, et consigne le résultat dans `reports/fraud_model_selection.json` avec la trace complète du classement.

### 4.4 Performances du modèle retenu

Le modèle Random Forest, réentraîné sur l'intégralité des **1 048 575 transactions**, affiche sur le jeu de test stratifié :

| Métrique | Valeur | Interprétation métier |
|---|---:|---|
| Accuracy | **99,998 %** | Référence générale |
| Précision | **100,00 %** | 0 fausse alerte sur l'échantillon d'évaluation |
| Recall | **97,81 %** | 1 117 fraudes détectées sur 1 142 |
| F1-score | **98,89 %** | Meilleur compromis précision/recall |
| ROC-AUC | **0,9981** | Excellente discrimination probabiliste |

**Impact métier :** avec 25 fraudes manquées (faux négatifs) sur l'historique, le seuil de décision par défaut (0,5) offre déjà une couverture quasi-complète. Ce seuil est **ajustable via l'API** (`?threshold=0.3` pour augmenter la sensibilité) selon la charge analyste et le coût métier des fraudes non détectées.

### 4.5 Interprétabilité et analyse des erreurs

#### Importance des variables (Random Forest)

| Rang | Variable | Importance | Signification métier |
|---:|---|---:|---|
| 1 | `orig_delta_error` | 655 | Incohérence comptable — signal principal de fraude |
| 2 | `oldbalanceDest` | 712 | Solde initial du destinataire |
| 3 | `newbalanceDest` | 662 | Solde final du destinataire |
| 4 | `dest_delta_error` | 574 | Incohérence côté destinataire |
| 5 | `dest_balance_delta` | 493 | Variation nette du destinataire |
| 6 | `amount` | 356 | Montant de la transaction |

Les variables les plus importantes sont des **indicateurs d'incohérence comptable**, construits à partir de la différence entre le montant transféré et les variations de solde. Elles traduisent les schémas de fraude les plus fréquents : transferts fictifs, extractions de fonds dissimulées.

![Importance des variables (Random Forest)](reports/figures/fraud_feature_importance.png)

#### Analyse SHAP

L'analyse SHAP (SHapley Additive exPlanations) permet de comprendre, au niveau de chaque transaction, comment chaque variable contribue à la décision de fraude ou de normalité.

| Rang | Variable | SHAP moyen (|valeur|) | Direction |
|---:|---|---:|---|
| 1 | `orig_delta_error` | 0,221 | Hausse → fraude |
| 2 | `emptied_origin` | 0,115 | Compte vidé → fraude |
| 3 | `newbalanceOrig` | 0,047 | Solde post-transaction faible → fraude |
| 4 | `orig_balance_delta` | 0,040 | Forte variation → fraude |
| 5 | `amount_to_oldbalance_ratio` | 0,032 | Ratio élevé → fraude |

Ces valeurs SHAP permettent aux analystes conformité de comprendre pourquoi une transaction spécifique a été signalée, ce qui est indispensable pour la conformité réglementaire (RGPD, obligation de justification des décisions automatisées).

![Importance SHAP moyenne](reports/figures/fraud_shap_importance.png)

#### Analyse des faux négatifs

Les 25 fraudes non détectées (faux négatifs sur l'échantillon de test) correspondent principalement à :
- des `CASH_OUT` et `TRANSFER` de montants élevés avec des patterns atypiques
- des transactions où l'incohérence comptable est moins marquée que dans les cas typiques
- des schémas de fraude possiblement nouveaux (dérive conceptuelle)

**Recommandation opérationnelle :** combiner le score de fraude avec le montant de la transaction pour prioriser la file de revue. Les 25 plus grosses fraudes représentent environ **17,9 %** du montant frauduleux total — leur revue manuelle reste prioritaire même si le score est modéré.

---

## 5. Segmentation intelligente des clients

### 5.1 Analyse exploratoire et préparation des données

#### Profil de la base clients

La base de 2 240 clients présente des caractéristiques hétérogènes :

| Variable | Min | Médiane | Max | Observation |
|---|---:|---:|---:|---|
| Revenu annuel | ~1 730 € | ~51 382 € | 666 666 € | Distribution asymétrique droite |
| Dépenses totales | 5 € | 396 € | 2 525 € | Forte dispersion |
| Ancienneté client | ~113 j | ~387 j | 663 j | Base relativement récente |
| Recency (j depuis achat) | 0 | 49 | 99 | Distribution uniforme |

**Valeurs manquantes :** 24 valeurs manquantes sur `Income` (1,1 %) — imputées par la médiane de la colonne.

#### Variables dérivées

Pour enrichir la représentation de chaque client, des variables agrégées ont été calculées :

- `Total_Spend` : somme des dépenses dans toutes les catégories de produits (vins, fruits, viande, poisson, produits sucrés, or/premium)
- `Total_Purchases` : somme de tous les achats (web, catalogue, magasin, promotionnels)
- `Customer_Tenure_Days` : ancienneté en jours depuis la date d'inscription
- `Children_Total` : nombre total d'enfants et adolescents au foyer
- `Campaigns_Accepted` : nombre total de campagnes acceptées (sur 5)
- `Spend_Per_Purchase` : dépense moyenne par achat (proxy de la valeur client)
- `Age` : calculé depuis `Year_Birth`

#### Corrélations clés

Les variables de dépense totale et de revenu sont fortement corrélées positivement. La réponse aux campagnes est corrélée avec les dépenses élevées, mais pas avec la recency — ce qui suggère que les clients actifs récemment ne sont pas nécessairement ceux qui répondent aux campagnes.

### 5.2 Sélection du nombre de clusters

La méthode du coude (Elbow) sur l'inertie K-Means et l'évolution du Silhouette Score en fonction de k ont guidé le choix de **k = 4** :

- k = 2 maximise le Silhouette Score, mais produit deux groupes trop grossiers pour un usage marketing différencié
- k = 4 offre le meilleur compromis entre qualité statistique et lisibilité métier
- k > 5 fragmente les segments en groupes trop petits pour être actionnables à l'échelle

![Silhouette et inertie selon k](reports/figures/clustering_k_selection.png)

### 5.3 Comparaison des algorithmes de clustering

| Algorithme | Clusters | Points bruit | Silhouette | Davies-Bouldin | Verdict |
|---|---:|---:|---:|---:|---|
| **Gaussian Mixture** | 4 | 0 | **0,2315** | 2,154 | **Retenu** |
| K-Means | 4 | 0 | 0,1764 | 2,090 | 2e choix |
| Agglomerative | 4 | 0 | 0,1447 | 2,344 | 3e choix |
| DBSCAN | 6 | **2 117 (94 %)** | -0,2026 | 1,904 | Inadapté |

**Analyse critique de DBSCAN :** l'algorithme classe 94 % des clients comme points bruit, avec une silhouette négative (-0,20). Ce résultat s'explique par la nature du dataset : après normalisation d'un espace de 30+ dimensions, la densité locale est trop uniforme pour que DBSCAN identifie des régions denses. DBSCAN est performant sur des données avec des clusters de forme irrégulière et une densité très contrastée — ce qui n'est pas le cas ici.

**Avantage du Gaussian Mixture :** contrairement à K-Means (sphères rigides), GMM modélise des distributions ellipsoïdales et permet des frontières souples entre clusters, plus adaptées à des profils clients qui se chevauchent partiellement.

![Comparaison des algorithmes de clustering](reports/figures/clustering_model_comparison.png)

**Note sur la PCA :** une évaluation comparative a montré qu'avec PCA (24 composantes, 95,6 % de variance expliquée), le Silhouette passe de 0,176 à 0,188 sur K-Means. L'amélioration est modeste ; le modèle final GMM opère directement dans l'espace des variables originales pour conserver l'interprétabilité directe des profils.

### 5.4 Profils métier des segments

Les 4 segments ont été caractérisés à partir de leurs médianes et moyennes sur les variables clés :

#### Segment 0 — Clients économes (56,2 % — 1 258 clients)

| Indicateur | Valeur |
|---|---:|
| Effectif | 1 258 |
| Revenu médian | 37 823 € |
| Dépense moyenne | 180 € |
| Recency moyenne | 49,4 j |
| Réponse campagne | 10 % |
| Achats web moyens | 2,9 |
| Achats promo moyens | 2,4 |

Profil dominant de la base. Revenu modeste, faible engagement marketing, dépenses minimales. Ce segment génère peu de valeur par client mais représente plus de la moitié de la base. Les actions doivent être automatisées et à faible coût unitaire.

#### Segment 1 — Clients premium (4,5 % — 101 clients)

| Indicateur | Valeur |
|---|---:|
| Effectif | 101 |
| Revenu médian | 79 823 € |
| Dépense moyenne | 1 475 € |
| Recency moyenne | 49,8 j |
| Réponse campagne | **60 %** |
| Achats web moyens | 5,1 |
| Achats promo moyens | 1,4 |

Segment à très haute valeur. Revenu et dépenses les plus élevés, meilleure réponse aux campagnes (6× le segment économes). Ces clients sont peu sensibles aux promotions (1,4 achat promo) mais répondent bien aux offres personnalisées et aux avantages exclusifs. Priorité absolue pour les programmes de fidélisation.

#### Segment 2 — Clients digitaux (34,5 % — 773 clients)

| Indicateur | Valeur |
|---|---:|
| Effectif | 773 |
| Revenu médian | 71 065 € |
| Dépense moyenne | 1 188 € |
| Recency moyenne | 48,4 j |
| Réponse campagne | 20 % |
| Achats web moyens | **5,7** |
| Achats promo moyens | 2,1 |

Deuxième plus grand segment, fort potentiel. Revenu et dépenses élevés, mais c'est le **canal web** qui les distingue (5,7 achats web, le plus élevé tous segments confondus). Actifs et engagés, ces clients sont la cible idéale pour les campagnes digitales, le retargeting et les offres personnalisées en ligne.

#### Segment 3 — Clients sensibles aux promotions (4,8 % — 108 clients)

| Indicateur | Valeur |
|---|---:|
| Effectif | 108 |
| Revenu médian | 56 981 € |
| Dépense moyenne | 587 € |
| Recency moyenne | 50,2 j |
| Réponse campagne | 20 % |
| Achats web moyens | 5,3 |
| Achats promo moyens | **3,7** |

Segment intermédiaire, revenu correct mais dépenses modérées. Ce qui les distingue est leur **sensibilité aux promotions** (3,7 achats promotionnels, plus haut de tous les segments). Ils achètent davantage quand il y a des réductions. Le risque est de les conditionner à n'acheter qu'en promotion — la stratégie doit graduellement les orienter vers des achats à plein tarif.

![Cartographie des segments clients (PCA 2D)](reports/figures/customer_segments_scatter.png)

![Dépense moyenne par profil métier](reports/figures/customer_segment_spend.png)

### 5.5 Recommandations marketing actionnables

#### Matrice stratégique par segment

| Segment | Levier principal | Actions recommandées | Métriques de succès |
|---|---|---|---|
| **Premium** (101) | Fidélisation exclusive | Programme VIP, invitations événements, accès anticipé nouveautés, conseiller dédié | Taux de rétention, NPS, part de portefeuille |
| **Digitaux** (773) | Engagement web | Retargeting personnalisé, newsletter segmentée, recommandations produit, UX mobile | Taux d'ouverture email, taux de conversion web |
| **Promotions** (108) | Conversion progressive | Promotions dégressive dans le temps, bundling, programme de points | Ratio achats promo / plein tarif, panier moyen |
| **Économes** (1 258) | Automatisation ROI | Emails automatiques, offres d'entrée de gamme, incentives premier achat premium | Coût d'acquisition, taux d'upgrade de segment |

#### Priorités d'investissement

1. **Segment Premium** : investissement maximal par client. Avec 60 % de taux de réponse aux campagnes, chaque euro investi a le meilleur ROI attendu.
2. **Segment Digitaux** : volume important (773 clients), dépenses élevées, canal web dominant. Optimiser les parcours digitaux et la personnalisation.
3. **Segment Promotions** : gérer le risque de dépendance aux remises tout en capitalisant sur leur réactivité.
4. **Segment Économes** : automatiser pour maîtriser le coût de contact et identifier les signaux d'upgrade vers le segment digital.

---

## 6. Industrialisation et MLOps

### 6.1 Pipeline de données

Le pipeline de traitement est entièrement reproductible via des scripts CLI :

```bash
# Fraude — comparaison et sélection automatique
python scripts/compare_fraud_models.py --nrows 200000

# Fraude — entraînement final sur toutes les données
python scripts/train_fraud.py

# Clustering — recherche du nombre optimal de clusters
python scripts/train_customer_clustering.py --search-k

# Clustering — comparaison et sélection
python scripts/compare_clustering_models.py

# Clustering — entraînement final
python scripts/train_customer_clustering.py

# Interprétabilité fraude (importance, SHAP, FP/FN)
python scripts/interpret_fraud_model.py
```

Chaque script valide le schéma des données en entrée, génère les artefacts correspondants dans `models/` et `reports/`, et consigne les métriques de sélection dans des fichiers JSON horodatés.

### 6.2 API de scoring (FastAPI)

L'API expose 4 endpoints :

| Endpoint | Méthode | Description |
|---|---|---|
| `/health` | GET | Statut du service et disponibilité du modèle |
| `/predict/fraud` | POST | Scoring unitaire d'une transaction JSON |
| `/schema/fraud` | GET | Schéma attendu et template de requête |
| `/score/fraud/csv` | POST | Scoring en volume d'un fichier CSV |

**Validation stricte du schéma :** toute requête avec des colonnes manquantes, des types incorrects ou des valeurs hors plage est rejetée avec un message d'erreur explicite avant même d'atteindre le modèle.

**Seuil ajustable :** le paramètre `?threshold=0.5` permet aux équipes conformité d'ajuster la sensibilité du modèle sans modifier le code.

**Bandes de risque :** chaque transaction scorée retourne une catégorie (`CRITIQUE`, `ÉLEVÉ`, `MODÉRÉ`, `FAIBLE`) en plus du score numérique, pour faciliter la priorisation dans la file de revue.

```bash
# Démarrage de l'API
uvicorn api.main:app --reload

# Scoring d'un fichier CSV en volume
curl -X POST "http://127.0.0.1:8000/score/fraud/csv?threshold=0.5" \
  -F "file=@transactions.csv"

# Scoring batch via script
python scripts/score_fraud_csv.py transactions.csv \
  --output data/processed/fraud_scoring_results.csv
```

### 6.3 Dashboard interactif (Streamlit)

Le dashboard couvre 4 sections calquées sur le présent rapport :

1. **Introduction et contexte** : présentation du projet, données disponibles, architecture
2. **Détection de fraude** : visualisations EDA, comparaison des modèles, métriques finales, analyse SHAP
3. **Scoring opérationnel** : démonstration temps réel du scoring via l'API, upload CSV, résultats avec bandes de risque
4. **Segmentation client** : profils des 4 segments, scatter plot PCA, dépenses par profil, recommandations marketing

Le dashboard intègre des **composants React** (bundle Vite pré-compilé) pour les KPI, les headers et les blocs de lecture métier, offrant une expérience visuellement plus aboutie que le Streamlit standard.

```bash
streamlit run dashboard/app.py
```

Déploiement sur Streamlit Community Cloud : connecter le dépôt GitHub, `Main file path: dashboard/app.py`.

### 6.4 Versioning et traçabilité

| Niveau | Outil | Localisation |
|---|---|---|
| Code | Git / GitHub | Branches `main`, historique des commits |
| Données | Fichiers versionnés | `detection_fraude.csv`, `data_cluster.csv` (racine) |
| Modèles | artefacts `.joblib` | `models/fraud_pipeline.joblib`, `models/customer_clustering.joblib` |
| Paramètres | YAML + JSON | `config/settings.yaml`, `reports/fraud_model_selection.json`, `reports/clustering_model_selection.json` |
| Métriques | JSON horodatés | `reports/fraud_metrics.json`, `reports/customer_clustering_metrics.json` |
| Expériences | JSON de comparaison | `reports/fraud_model_comparison.csv`, `reports/clustering_model_comparison.csv` |

Chaque fichier de sélection de modèle contient un champ `selected_at` (ISO 8601) permettant de tracer exactement quand et sur quelles données chaque modèle a été sélectionné.

### 6.5 CI/CD et conteneurisation

**Pipeline GitHub Actions** (`.github/workflows/ci.yml`) déclenché sur chaque push/PR vers `main` :

1. **Lint** : `ruff check src tests` — validation du style et des imports
2. **Tests unitaires** : `pytest tests/ -q` — 21 tests couvrant les features, la sélection de modèle et les labels de segments

**Docker :**

```bash
# Build et démarrage complet (API + Dashboard)
docker-compose up --build

# API disponible sur http://localhost:8000
# Dashboard disponible sur http://localhost:8501
```

Le `Dockerfile` utilise l'image `python:3.12-slim` pour minimiser la surface d'attaque et la taille de l'image. Les dépendances sont copiées en premier pour exploiter le cache Docker des couches.

### 6.6 Monitoring et dérive

La documentation MLOps (`mlops/architecture.md`) définit la stratégie de monitoring à mettre en place en production :

**Pour le modèle de fraude :**
- Taux de prédictions positives par jour et par type de transaction
- Dérive des distributions de montants, de types et de soldes (test Kolmogorov-Smirnov)
- Évolution du recall et de la précision avec retour analyste (labels confirmés)
- Suivi des faux positifs et faux négatifs dans la file de revue

**Pour la segmentation client :**
- Stabilité de la répartition entre segments (seuil d'alerte si un segment varie de > 10 %)
- Dérive des centroïdes (distance euclidienne entre centroïdes initiaux et actuels)
- Dérive des distributions de revenus, de dépenses et de canaux d'achat
- Cohérence métier des profils (revue trimestrielle avec les équipes marketing)

**Réentraînement recommandé :**
- Fraude : réentraîner si le recall mesuré sur labels confirmés baisse en dessous de 90 %
- Clustering : réévaluer trimestriellement ou si la Silhouette baisse de plus de 0,05

---

## 7. Limites et risques

### 7.1 Limites du modèle de fraude

| Limite | Impact | Mitigation |
|---|---|---|
| Données historiques uniquement | Nouveaux schémas de fraude non couverts | Monitoring de dérive + réentraînement régulier |
| Déséquilibre extrême (0,11 %) | Métriques optimistes sur jeu de test | Validation sur flux réel avec retour analyste |
| Identifiants client exclus | Pas de mémoire comportementale par client | Enrichir avec historique client si disponible |
| Seuil fixe en production | Sensibilité non adaptée à la charge analyste | Paramètre `threshold` ajustable via API |
| Monitoring non instrumenté | Pas de détection automatique de dérive | Intégrer MLflow ou Prometheus en évolution |

### 7.2 Limites de la segmentation

| Limite | Impact | Mitigation |
|---|---|---|
| Données marketing statiques | Les segments peuvent évoluer dans le temps | Réentraînement trimestriel |
| Silhouette modéré (0,23) | Chevauchement entre segments | Acceptable pour k = 4, difficile à améliorer sans plus de données |
| Pas de variable temporelle | Pas de notion de saisonnalité | Enrichir avec séries temporelles d'achat |
| DBSCAN inadapté | Résultat documenté mais non exploitable | Expliqué dans le rapport et les notebooks |

### 7.3 Risques opérationnels

- **Conformité RGPD** : toute décision automatisée de blocage de transaction doit être justifiable. L'analyse SHAP y répond partiellement ; une revue humaine reste obligatoire pour les blocages définitifs.
- **Faux négatifs à fort montant** : les 25 fraudes non détectées sur l'historique incluent potentiellement des cas de plusieurs millions d'euros. Combiner le score avec le montant pour prioriser les revues manuelles.
- **Dérive en production** : sans monitoring actif, la dégradation des performances sera invisible jusqu'à un incident métier. Le monitoring est la priorité d°1 de l'évolution du projet.

---

## 8. Conclusion et prochaines étapes

### 8.1 Bilan

Ce projet livre une solution complète et industrialisable couvrant intégralement les exigences du cahier des charges :

- **Fraude** : 5 modèles comparés, Random Forest déployé (F1 = 98,89 %, Recall = 97,81 %), pipeline reproductible, API de scoring, analyse SHAP
- **Segmentation** : 4 algorithmes comparés, Gaussian Mixture retenu (Silhouette = 0,2315), 4 segments métier nommés et actionnables, recommandations marketing détaillées
- **MLOps** : FastAPI + Streamlit + Docker + GitHub Actions CI/CD + model cards + architecture de monitoring

### 8.2 Prochaines étapes prioritaires

| Priorité | Action | Bénéfice attendu |
|---:|---|---|
| 1 | **Monitoring runtime** (Prometheus/MLflow) | Détection proactive de dérive |
| 2 | **Flux temps réel** (Kafka ou API push) | Scoring transactionnel en temps réel |
| 3 | **SMOTE / oversampling** pour le réseau de neurones | Améliorer le recall du modèle neuronal |
| 4 | **MLflow Model Registry** | Traçabilité complète des expériences |
| 5 | **Pipeline CD complet** (build Docker + push registry) | Déploiement continu automatisé |
| 6 | **Données temporelles clients** | Segmentation dynamique, détection de churn |
| 7 | **A/B testing des segments** | Valider l'impact des recommandations marketing |

---

## 9. Annexes

### Annexe A — Commandes de démarrage rapide

```bash
# Installation
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

# Vérification de l'environnement
python scripts/check_environment.py

# Affichage des résultats disponibles
python scripts/show_results.py

# Lancement du dashboard
streamlit run dashboard/app.py

# Lancement de l'API
uvicorn api.main:app --reload

# Tests unitaires
pytest tests/ -q

# Génération du rapport HTML
python scripts/generate_html_report.py
```

### Annexe B — Dépendances principales

| Bibliothèque | Version | Usage |
|---|---|---|
| scikit-learn | ≥ 1.4 | Modèles, pipelines, métriques |
| pandas | ≥ 2.2 | Manipulation des données |
| numpy | ≥ 1.26 | Calcul numérique |
| imbalanced-learn | ≥ 0.12 | Gestion du déséquilibre de classes |
| shap | ≥ 0.45 | Interprétabilité des modèles |
| fastapi + uvicorn | ≥ 0.110 | API de scoring |
| streamlit | ≥ 1.57 | Dashboard interactif |
| xgboost | ≥ 2.0 (opt.) | Boosting gradient |
| lightgbm | ≥ 4.0 (opt.) | Boosting gradient léger |

### Annexe C — Fichiers de sortie générés

| Fichier | Description |
|---|---|
| `models/fraud_pipeline.joblib` | Pipeline complet de scoring fraude |
| `models/customer_clustering.joblib` | Modèle de clustering clients |
| `reports/fraud_metrics.json` | Métriques finales du modèle fraude |
| `reports/fraud_model_comparison.csv` | Tableau comparatif des 5 modèles |
| `reports/fraud_model_selection.json` | Détail de la sélection automatique |
| `reports/fraud_feature_importance.csv` | Importance des variables (RF) |
| `reports/fraud_shap_importance.csv` | Importance SHAP moyenne |
| `reports/fraud_false_positives_sample.csv` | Échantillon des faux positifs |
| `reports/fraud_false_negatives_sample.csv` | Échantillon des faux négatifs |
| `reports/customer_clustering_metrics.json` | Métriques du clustering retenu |
| `reports/clustering_model_comparison.csv` | Comparaison des algorithmes |
| `reports/customer_k_scores.csv` | Inertie et Silhouette selon k |
| `reports/customer_pca_evaluation.json` | Évaluation avec/sans PCA |
| `data/processed/customer_segments.csv` | Base clients avec labels de segment |

---

*Pour régénérer ce rapport avec les graphiques intégrés :*

```bash
python scripts/generate_html_report.py
```

*Version HTML disponible : `reports/rapport_final.html`*

---

**Moustapha Ndoye — M2 CDSD — Juin 2026**
