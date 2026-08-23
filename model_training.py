from sqlalchemy import create_engine
import urllib

server = 'DESKTOP-AS6NJLR'
database = 'credit_scoring_db'

params = urllib.parse.quote_plus(
    f'DRIVER={{ODBC Driver 17 for SQL Server}};'
    f'SERVER={server};'
    f'DATABASE={database};'
    f'Trusted_Connection=yes;'
)

engine = create_engine(f'mssql+pyodbc:///?odbc_connect={params}')
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

df = pd.read_csv('data/application_train_final.csv')
print(df.shape)
# On enlève SK_ID_CURR (identifiant, pas une variable prédictive) et TARGET (la cible)
X = df.drop(columns=['SK_ID_CURR', 'TARGET'])
y = df['TARGET']

# Gérer les valeurs manquantes restantes (moyenne pour les colonnes numériques)
X = X.fillna(X.mean(numeric_only=True))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train : {X_train.shape}, Test : {X_test.shape}")
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"Avant SMOTE : {y_train.value_counts().to_dict()}")
print(f"Après SMOTE : {pd.Series(y_train_balanced).value_counts().to_dict()}")
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_balanced, y_train_balanced)

y_pred_lr = log_reg.predict(X_test)
y_proba_lr = log_reg.predict_proba(X_test)[:, 1]

print("=== Logistic Regression ===")
print(f"AUC-ROC : {roc_auc_score(y_test, y_proba_lr):.4f}")
print(classification_report(y_test, y_pred_lr))
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_balanced, y_train_balanced)

y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

print("=== Random Forest ===")
print(f"AUC-ROC : {roc_auc_score(y_test, y_proba_rf):.4f}")
print(classification_report(y_test, y_pred_rf))
xgb = XGBClassifier(random_state=42, eval_metric='logloss')
xgb.fit(X_train_balanced, y_train_balanced)

y_pred_xgb = xgb.predict(X_test)
y_proba_xgb = xgb.predict_proba(X_test)[:, 1]

print("=== XGBoost ===")
print(f"AUC-ROC : {roc_auc_score(y_test, y_proba_xgb):.4f}")
print(classification_report(y_test, y_pred_xgb))

import shap 

# Créer l'explainer SHAP pour XGBoost
explainer = shap.TreeExplainer(xgb)

# Calculer les valeurs SHAP sur un échantillon du test (pour aller plus vite)
X_test_sample = X_test.sample(1000, random_state=42)
shap_values = explainer.shap_values(X_test_sample)

print("Valeurs SHAP calculées !")
shap.summary_plot(shap_values, X_test_sample, show=False)
import matplotlib.pyplot as plt
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=150)
plt.close()
print("Graphique summary sauvegardé : shap_summary.png")
# Prendre le premier client de l'échantillon
client_index = 0

shap.waterfall_plot(
    shap.Explanation(
        values=shap_values[client_index],
        base_values=explainer.expected_value,
        data=X_test_sample.iloc[client_index],
        feature_names=X_test_sample.columns.tolist()
    ),
    show=False
)
plt.tight_layout()
plt.savefig('shap_waterfall_client1.png', dpi=150)
plt.close()
print("Graphique waterfall sauvegardé : shap_waterfall_client1.png")
# Prédire sur TOUTES les données (train + test réunis), pas juste le test
X_full = X  # rappel : X contient toutes les colonnes sauf SK_ID_CURR et TARGET
X_full = X_full.fillna(X_full.mean(numeric_only=True))

# Score de risque (probabilité de défaut) pour chaque client
proba_risque = xgb.predict_proba(X_full)[:, 1]

# Créer un tableau résultat avec l'identifiant client et son score
resultats = pd.DataFrame({
    'SK_ID_CURR': df['SK_ID_CURR'],
    'TARGET_REEL': df['TARGET'],
    'PROBA_RISQUE': proba_risque,
    'SCORE_RISQUE_PCT': (proba_risque * 100).round(2)
})

# Catégoriser le risque en 3 niveaux (utile pour le dashboard)
def categoriser_risque(proba):
    if proba < 0.10:
        return 'Faible'
    elif proba < 0.30:
        return 'Moyen'
    else:
        return 'Élevé'

resultats['NIVEAU_RISQUE'] = resultats['PROBA_RISQUE'].apply(categoriser_risque)

print(resultats.head(10))
print(resultats['NIVEAU_RISQUE'].value_counts())
resultats.to_sql('credit_scores', engine, if_exists='replace', index=False)
print("Table 'credit_scores' créée dans SQL Server !")