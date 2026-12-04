# Variante prévisionnelle : prévoir la mortalité de l'année t
# avec uniquement des informations connues à la fin de l'année précédente.
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr

panel = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'panel_ruminants_2020_2022.csv')
ind24 = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else 'indicateurs_2024.csv')
feats = ['tx_mortalite', 'tx_natalite', 'tx_exploitation', 'part_transhumance', 'tx_achat', 'taille_moy']
cle = ['Région', 'Espece']

def couples(annee_cible, annee_info, cible):
    """Variables de l'année annee_info, mortalité de l'année annee_cible."""
    info = panel[panel.Année == annee_info][cle + feats].rename(columns={f: f + '_prec' for f in feats})
    y = cible[cible.Année == annee_cible][cle + ['tx_mortalite']]
    d = y.merge(info, on=cle).dropna(subset=['tx_mortalite', 'tx_mortalite_prec'])
    d['annee_cible'] = annee_cible
    return d

d21 = couples(2021, 2020, panel)
d22 = couples(2022, 2021, panel)
d24 = couples(2024, 2022, ind24)      # 2023 non publiée : écart de deux ans

def matrice(d, colonnes=None):
    X = pd.get_dummies(d[[f + '_prec' for f in feats] + cle], columns=cle, dtype=float)
    if colonnes is not None:
        X = X.reindex(columns=colonnes, fill_value=0)
    return X

def evaluer(train, test, nom):
    X_train = matrice(train); y_train = train.tx_mortalite
    X_test = matrice(test, X_train.columns); y_test = test.tx_mortalite
    med = X_train.median()
    X_train = X_train.fillna(med); X_test = X_test.fillna(med)
    res = []
    modeles = {'Persistance (mortalité de l\'année précédente)': None,
               'Régression linéaire': LinearRegression(),
               'Gradient boosting': GradientBoostingRegressor(n_estimators=300, max_depth=2,
                                                              learning_rate=0.05, random_state=42)}
    for n, mo in modeles.items():
        if mo is None:
            y_pred = test.tx_mortalite_prec.values
        else:
            mo.fit(X_train, y_train); y_pred = mo.predict(X_test)
        res.append([nom, n, len(train), len(test), mean_absolute_error(y_test, y_pred),
                    r2_score(y_test, y_pred), spearmanr(y_test, y_pred)[0]])
    return res

res = evaluer(d21, d22, 'Cible 2022 (infos 2021)') + \
      evaluer(pd.concat([d21, d22]), d24, 'Cible 2024 (infos 2022)')
out = pd.DataFrame(res, columns=['Test', 'Modèle', 'n_train', 'n_test', 'MAE', 'R2', 'Spearman'])
out.to_csv('prevision_decalee.csv', index=False)
print(out.round(2).to_string())

# Alertes (règle commune : seuil orange = médiane des années d'apprentissage)
def seuils(annees):
    return panel[panel.Année.isin(annees)].groupby('Espece').tx_mortalite.median()
def alertes(test, y_pred, s):
    a = test.tx_mortalite > test.Espece.map(s); b = pd.Series(y_pred, index=test.index) > test.Espece.map(s)
    return round(100 * (a == b).mean(), 1), f"{(a & b).sum()}/{a.sum()}"
lignes = []
for nom, train, test, ans in [('2022', d21, d22, [2020, 2021]), ('2024', pd.concat([d21, d22]), d24, [2020, 2021, 2022])]:
    X_train = matrice(train); X_test = matrice(test, X_train.columns); med = X_train.median()
    gb = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, random_state=42)
    gb.fit(X_train.fillna(med), train.tx_mortalite)
    s = seuils(ans)
    lignes.append([nom, 'Persistance', *alertes(test, test.tx_mortalite_prec.values, s)])
    lignes.append([nom, 'Gradient boosting', *alertes(test, gb.predict(X_test.fillna(med)), s)])
al = pd.DataFrame(lignes, columns=['Cible', 'Modèle', 'Alertes correctes (%)', 'Sensibilité'])
al.to_csv('prevision_decalee_alertes.csv', index=False)
print(al.to_string())
