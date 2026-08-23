# credit-scoring-fintech-project

## Contexte
Projet de data science appliqué à la finance : prédire la probabilité qu'un client fasse défaut sur un prêt, à partir du dataset **Home Credit Default Risk** (Kaggle).

## Architecture du projet
Dataset Kaggle (CSV, 5 tables)
→ Import SQL Server (nettoyage, conversion de types)
→ Jointures et agrégations SQL (feature engineering niveau 1)
→ Extraction Python (feature engineering niveau 2 : ratios, encodage)
→ Modèles Machine Learning (Logistic Regression, Random Forest, XGBoost)
→ Interprétation SHAP
→ Réinjection des scores dans SQL Server
→ Dashboard Power BI

## Stack technique
- **SQL Server** : stockage, nettoyage, jointures entre 5 tables
- **Python** : pandas, scikit-learn, XGBoost, imbalanced-learn (SMOTE), SHAP
- **Power BI** : visualisation des résultats

## Résultats des modèles

| Modèle | AUC-ROC |
|---|---|
| Logistic Regression | 0.614 |
| Random Forest | 0.709 |
| **XGBoost** | **0.742** |

## Variables les plus influentes (SHAP)
Le nombre de crédits déjà approuvés, le nombre de refus passés et le nombre de retards de paiement sont les variables qui influencent le plus les prédictions du modèle.

## Dashboard Power BI
Le dashboard permet de visualiser :
- La répartition des clients par niveau de risque
- La validation du modèle (taux de défaut réel croissant avec le niveau de risque prédit)
- Une vue démographique du risque

## Fichiers du projet
- `feature_engineering.py` : connexion SQL, chargement, préparation des données
- `model_training.py` : entraînement des modèles, SHAP, réinjection SQL
- `Dashboard_Credit_Scoring.pbix` : dashboard Power BI
- `requirements.txt` : dépendances Python

## Auteur
Sarah Kadid — Projet réalisé dans le cadre d'une recherche d'alternance Data Science / Big Data en finance
