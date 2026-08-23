import pandas as pd
from sqlalchemy import create_engine
import urllib

# Paramètres de connexion (adaptez le nom du serveur si besoin)
server = 'DESKTOP-AS6NJLR'  # ou 'localhost' 
database = 'credit_scoring_db'

params = urllib.parse.quote_plus(
    f'DRIVER={{ODBC Driver 17 for SQL Server}};'
    f'SERVER={server};'
    f'DATABASE={database};'
    f'Trusted_Connection=yes;'
)

engine = create_engine(f'mssql+pyodbc:///?odbc_connect={params}')

print("Connexion établie !")

query = "SELECT * FROM application_train_enriched"
df = pd.read_sql(query, engine)

print(df.shape)
df.head()

# Voir les types de colonnes
df.info()

# Voir combien de valeurs manquantes par colonne
df.isnull().sum()

# Distribution de la target (déséquilibre de classes)
df['TARGET'].value_counts(normalize=True)

# Ratio revenu / crédit demandé (capacité de remboursement)
df['RATIO_CREDIT_INCOME'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']

# Ratio annuité / revenu (poids de la mensualité sur le budget)
df['RATIO_ANNUITY_INCOME'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']

# Âge du client en années (DAYS_BIRTH est négatif et en jours)
df['AGE_YEARS'] = -df['DAYS_BIRTH'] / 365

# Ancienneté emploi en années
df['EMPLOYED_YEARS'] = -df['DAYS_EMPLOYED'] / 365

# Remplacer les valeurs manquantes des variables issues de bureau/previous par 0 
# (logique : pas d'historique = 0 crédit, pas 'valeur manquante')
cols_to_fill = ['nb_credits_bureau', 'nb_credits_actifs', 'nb_paiements', 
                 'nb_retards', 'nb_demandes_precedentes', 'nb_refus', 'nb_approuves']
df[cols_to_fill] = df[cols_to_fill].fillna(0)

from sklearn.preprocessing import LabelEncoder

cat_cols = ['NAME_CONTRACT_TYPE', 'CODE_GENDER']  # ajoutez d'autres colonnes texte si besoin

le = LabelEncoder()
for col in cat_cols:
    df[col] = df[col].fillna('Unknown')
    df[col] = le.fit_transform(df[col])
    df.to_csv('data/application_train_final.csv', index=False)
print("Fichier sauvegardé !")