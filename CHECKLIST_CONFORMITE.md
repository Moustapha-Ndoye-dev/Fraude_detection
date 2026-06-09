# Checklist de conformité — Cahier des charges M2 CDSD

Référence : `projet_machine_learning_m2CDSD.docx`  
Dernière revue : **9 juin 2026**

**Synthèse : 47 / 49 exigences respectées** — le projet est globalement conforme. Les deux points partiels concernent le monitoring en production (documenté, non instrumenté) et les notebooks (structurés mais partiellement délégués aux scripts).

---

## Exercice 1 — Détection de fraude bancaire

### 1. Analyse exploratoire des données

- [x] Étude des transactions (`notebooks/01_eda_fraude.ipynb`, `scripts/profile_data.py`)
- [x] Analyse des montants (EDA + dashboard section fraude)
- [x] Étude des comportements suspects (features `orig_delta_error`, `emptied_origin`, etc.)
- [x] Visualisations (`dashboard/app.py`, `reports/rapport_final.html`)

### 2. Prétraitement

- [x] Gestion des valeurs manquantes — jeu fraude sans NA (contrôlé en EDA) ; validation schéma dans `loaders.py`
- [x] Encodage (`OneHotEncoder` sur `type` dans `src/ml_project/models/fraud.py`)
- [x] Normalisation (`StandardScaler` dans le pipeline)
- [x] Gestion du déséquilibre des classes (`class_weight="balanced"` / `balanced_subsample`)

### 3. Modélisation

- [x] Régression Logistique (`scripts/compare_fraud_models.py`)
- [x] Random Forest (modèle déployé en production : `models/fraud_pipeline.joblib`)
- [x] XGBoost (`requirements-optional.txt`, comparé dans `reports/fraud_model_comparison.csv`)
- [x] LightGBM (meilleur score comparatif, consigné dans `fraud_model_selection.json`)
- [x] Réseaux de neurones (`MLPClassifier` dans `fraud.py`)

### 4. Évaluation

- [x] Accuracy (`reports/fraud_metrics.json`)
- [x] Precision
- [x] Recall
- [x] F1-score
- [x] ROC-AUC

### 5. Interprétabilité

- [x] Importance des variables (`reports/fraud_feature_importance.csv`)
- [x] SHAP (`scripts/interpret_fraud_model.py`, `reports/fraud_shap_importance.csv`)
- [x] Analyse faux positifs / faux négatifs (`reports/fraud_false_positives_sample.csv`, `fraud_false_negatives_sample.csv`)

---

## Exercice 2 — Segmentation client (Clustering)

### 1. Analyse exploratoire

- [x] Profils clients (`notebooks/03_eda_segmentation.ipynb`)
- [x] Comportements d'achat (dépenses, canaux)
- [x] Analyse des revenus
- [x] Visualisations avancées (dashboard section segmentation)

### 2. Prétraitement

- [x] Encodage (`Education`, `Marital_Status`)
- [x] Normalisation (`StandardScaler`)
- [x] Gestion des valeurs manquantes (imputation `Income` via `SimpleImputer`)
- [x] PCA éventuelle — évaluée et documentée (`evaluate_pca_option`, `reports/customer_pca_evaluation.json`, notebook 04)

### 3. Clustering

- [x] K-Means (`scripts/compare_clustering_models.py`)
- [x] DBSCAN
- [x] Agglomerative Clustering
- [x] Gaussian Mixture Models (algorithme retenu en production)

### 4. Évaluation des clusters

- [x] Silhouette Score (`reports/customer_clustering_metrics.json`)
- [x] Elbow Method — inertie K-Means dans `reports/customer_k_scores.csv` + courbe notebook 04
- [x] Davies-Bouldin Score

### 5. Interprétation métier

- [x] Clients premium (`label_metier` dans `customer_segments.csv`)
- [x] Clients digitaux
- [x] Clients sensibles aux promotions
- [x] Clients dormants

### 6. Recommandations business

- [x] Fidélisation (`RAPPORT_FINAL.md`, dashboard)
- [x] Campagnes marketing
- [x] Personnalisation

---

## Partie commune — MLOps

### 1. Pipeline de données

- [x] Ingestion (`src/ml_project/data/loaders.py`)
- [x] Validation (`validate_fraud_input`, schéma colonnes)
- [x] Nettoyage automatique (feature engineering reproductible dans `features/`)

### 2. Versioning

- [x] Données (`detection_fraude.csv`, `data_cluster.csv` versionnés)
- [x] Modèles (`models/fraud_pipeline.joblib`, `models/customer_clustering.joblib`)
- [x] Paramètres (`config/settings.yaml`, JSON de sélection dans `reports/`)

### 3. Déploiement

- [x] FastAPI (`api/main.py`) — Flask non retenu, équivalent fonctionnel
- [x] Streamlit (`dashboard/app.py`) — Dash non retenu, dashboard interactif livré
- [x] Docker (`Dockerfile`, `docker-compose.yml`)

### 4. Monitoring

- [x] Suivi des performances — documenté (`mlops/architecture.md`, `notebooks/05_mlops_synthese.ipynb`)
- [x] Dérive des données — documenté
- [x] Stabilité modèles / clusters — documenté
- [ ] **Instrumentation runtime** (Prometheus, MLflow, alertes) — non implémenté ; évolution future décrite

### 5. CI/CD

- [x] GitHub — dépôt structuré, README, dépendances
- [x] Automatisation — workflow `.github/workflows/ci.yml` (pytest + ruff)
- [x] Déploiement continu — documenté (Streamlit Cloud, Docker) ; pipeline CD complet non branché

---

## Livrables attendus

- [x] Notebooks bien structurés (`notebooks/01` à `05`)
- [ ] **Notebooks avec sorties exécutées** — notebooks commentés mais orientés scripts ; relancer les cellules pour figures inline
- [x] Analyses détaillées (`RAPPORT_FINAL.md`)
- [x] Visualisations professionnelles (dashboard + rapport HTML)
- [x] Rapport technique (`RAPPORT_FINAL.md`, `reports/rapport_final.html`)
- [x] Interprétation métier (dashboard, `PRESENTATION_ENTREPRISE.md`)
- [x] Architecture MLOps (`mlops/architecture.md`, model cards)
- [x] Dashboard interactif (`streamlit run dashboard/app.py`)
- [x] Présentation finale (`PRESENTATION_ENTREPRISE.md`)

---

## Qualité du code et GitHub

- [x] README.md clair
- [x] Notebooks commentés
- [x] Structure organisée (`src/`, `scripts/`, `api/`, `dashboard/`, `mlops/`)
- [x] Dépendances (`requirements.txt`, `requirements-optional.txt`)
- [x] Explications d'exécution (README)
- [x] Résultats et interprétations (`reports/`, `show_results.py`)
- [x] Tests unitaires (`tests/`, 21 tests)
- [x] Dépôt GitHub professionnel

---

## Corrections appliquées lors de cette revue

| Action | Fichier / livrable |
| --- | --- |
| Ajout inertie (Elbow method) | `src/ml_project/models/clustering.py`, `reports/customer_k_scores.csv` |
| Évaluation PCA optionnelle | `evaluate_pca_option()`, `reports/customer_pca_evaluation.json` |
| Workflow CI GitHub Actions | `.github/workflows/ci.yml` |
| Notebook clustering enrichi | `notebooks/04_clustering_clients.ipynb` |
| Suppression fichier vide | `tmp2.txt` |
| Doc MLOps mise à jour | `mlops/architecture.md` |

---

## Commandes de vérification rapide

```bash
python scripts/check_environment.py
python scripts/show_results.py
python -m pytest tests -q
streamlit run dashboard/app.py
uvicorn api.main:app --reload
```
