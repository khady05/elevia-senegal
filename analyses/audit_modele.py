"""Audit du modèle : prétraitement dans un Pipeline (ajusté sur l'apprentissage seulement),
deux règles pour les flux non publiés (zéro ou valeur manquante imputée), validation glissante."""
import sys, warnings; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import spearmanr

src = sys.argv[1]
df = pd.read_excel(src)
m = {"Nombre total d’animaux": 'effectif', "Nombre total de femelles": 'femelles', "Nombre total d’animaux morts": 'morts',
     "Nombre total d’animaux nés vivants": 'nes', "Nombre total d'animaux vendus": 'vendus',
     "Nombre total d'animaux abattus pour la viande": 'abattus', "Nombre total d'animaux achetés": 'achetes',
     "Nombre total d’animaux en transhumance": 'transhum', "Nombre moyen d’animaux par ménage éleveur": 'taille_moy'}
d = df[df.Indicateur.isin(m)].copy(); d['v'] = d.Indicateur.map(m)
w = d.pivot_table(index=['Année', 'Région', 'Espece'], columns='v', values='Valeur').reset_index()
base = w[(w.Région != 'SENEGAL') & (w.Année >= 2020) & (w.effectif > 0) & w.Espece.isin(['Bovins', 'Ovins', 'Caprins'])
         & w.morts.notna()].copy()

def panel(regle):
    r = base.copy()
    f = (lambda s: s.fillna(0)) if regle == 'zero' else (lambda s: s)
    r['tx_mortalite'] = 100 * r.morts / r.effectif
    r['tx_natalite'] = 100 * r.nes / r.femelles
    r['tx_exploitation'] = 100 * (f(r.vendus) + f(r.abattus)) / r.effectif
    r['part_transhumance'] = 100 * f(r.transhum) / r.effectif
    r['tx_achat'] = 100 * f(r.achetes) / r.effectif
    return r.reset_index(drop=True)

num = ['tx_natalite', 'tx_exploitation', 'part_transhumance', 'tx_achat', 'taille_moy']
cat = ['Espece', 'Région']
def pipe(model):
    prep = ColumnTransformer([('num', SimpleImputer(strategy='median'), num),
                              ('cat', OneHotEncoder(handle_unknown='ignore'), cat)])
    return Pipeline([('prep', prep), ('model', model)])
modeles = lambda: {'Référence (moyenne)': DummyRegressor(), 'Régression linéaire': LinearRegression(),
                   'Forêt aléatoire': RandomForestRegressor(500, min_samples_leaf=2, random_state=42),
                   'Gradient boosting': GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, random_state=42)}

res = []
for regle in ['zero', 'manquant']:
    r = panel(regle)
    for an_tr, an_te in [([2020], 2021), ([2020, 2021], 2022)]:
        tr, te = r.Année.isin(an_tr), r.Année == an_te
        X_train, y_train = r.loc[tr, num + cat], r.loc[tr, 'tx_mortalite']
        X_test, y_test = r.loc[te, num + cat], r.loc[te, 'tx_mortalite']
        for n, mo in modeles().items():
            p = pipe(mo).fit(X_train, y_train); y_pred = p.predict(X_test)
            rho = spearmanr(y_test, y_pred)[0] if n != 'Référence (moyenne)' else np.nan
            res.append([regle, f"{an_tr[0]}-{an_tr[-1]} → {an_te}", n, len(y_train), len(y_test),
                        mean_absolute_error(y_test, y_pred), np.sqrt(mean_squared_error(y_test, y_pred)),
                        r2_score(y_test, y_pred), rho])
out = pd.DataFrame(res, columns=['Règle flux', 'Validation', 'Modèle', 'n_train', 'n_test', 'MAE', 'RMSE', 'R2', 'Spearman'])
out.to_csv('audit_modele.csv', index=False)
print(out.round(2).to_string())
