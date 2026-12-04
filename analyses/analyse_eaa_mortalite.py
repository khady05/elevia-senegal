"""Analyse EAA 2020-2022 (DAPSA/ANSD) : indicateurs technico-économiques des ruminants
et modèle prédictif du taux de mortalité (preuve de concept de gestion prédictive).
Entrée : EAA_2017_2022_T2_3_Flux_et_effectifs_des_animaux.xlsx"""
import sys, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.inspection import permutation_importance
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else 'EAA_2017_2022_T2_3_Flux_et_effectifs_des_animaux.xlsx'
df = pd.read_excel(src)
m = {"Nombre total d’animaux":'effectif', "Nombre total de femelles":'femelles', "Nombre total d’animaux morts":'morts',
     "Nombre total d’animaux nés vivants":'nes', "Nombre total d'animaux vendus":'vendus',
     "Nombre total d'animaux abattus pour la viande":'abattus', "Nombre total d'animaux achetés":'achetes',
     "Nombre total d’animaux en transhumance":'transhum', "Nombre moyen d’animaux par ménage éleveur":'taille_moy'}
d = df[df.Indicateur.isin(m)].copy(); d['v'] = d.Indicateur.map(m)
w = d.pivot_table(index=['Année','Région','Espece'], columns='v', values='Valeur').reset_index()
r = w[(w.Région!='SENEGAL') & (w.Année>=2020) & (w.effectif>0) & w.Espece.isin(['Bovins','Ovins','Caprins'])].copy()
r['tx_mortalite'] = 100*r.morts/r.effectif
r['tx_natalite'] = 100*r.nes/r.femelles
# Flux absents des tableaux publiés comptés comme nuls (hypothèse documentée dans le mémoire ;
# la règle alternative « valeur manquante » est testée dans audit_modele.py)
r['tx_exploitation'] = 100*(r.vendus.fillna(0)+r.abattus.fillna(0))/r.effectif
r['part_transhumance'] = 100*r.transhum.fillna(0)/r.effectif
r['tx_achat'] = 100*r.achetes.fillna(0)/r.effectif
r = r[r.tx_mortalite.notna()].sort_values(['Année','Région','Espece']).reset_index(drop=True)
r.to_csv('panel_ruminants_2020_2022.csv', index=False)

feats = ['tx_natalite','tx_exploitation','part_transhumance','tx_achat','taille_moy']
X = pd.get_dummies(r[feats+['Espece','Région']], columns=['Espece','Région'], dtype=float)
y = r.tx_mortalite
tr = r.Année < 2022; te = r.Année == 2022
X_train, y_train = X[tr].copy(), y[tr]   # apprentissage : 2020-2021
X_test, y_test = X[te].copy(), y[te]     # test : 2022
med = X_train[feats].median()            # médianes calculées sur l'apprentissage seulement
X_train[feats] = X_train[feats].fillna(med); X_test[feats] = X_test[feats].fillna(med)

models = {'Référence (moyenne)': DummyRegressor(), 'Régression linéaire': LinearRegression(),
          'Forêt aléatoire': RandomForestRegressor(500, min_samples_leaf=2, random_state=42),
          'Gradient boosting': GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, random_state=42)}
res, preds = [], {}
for n, mo in models.items():
    mo.fit(X_train, y_train); y_pred = mo.predict(X_test); preds[n] = y_pred
    res.append([n, mean_absolute_error(y_test, y_pred), np.sqrt(mean_squared_error(y_test, y_pred)),
                r2_score(y_test, y_pred)])
res = pd.DataFrame(res, columns=['Modèle','MAE','RMSE','R2']); res.to_csv('performances_modeles.csv', index=False)

gb = models['Gradient boosting']
pi = permutation_importance(gb, X_test, y_test, n_repeats=100, random_state=42)
imp = pd.Series(pi.importances_mean, index=X.columns)
imp = imp.groupby(lambda c: 'Région' if c.startswith('Région_') else ('Espèce' if c.startswith('Espece_') else c)).sum()
imp = (imp.clip(lower=0)/imp.clip(lower=0).sum()).sort_values(ascending=False)
imp.to_csv('importance_variables.csv', header=['importance'])

out = r[te][['Région','Espece','tx_mortalite']].copy(); out['prevu'] = preds['Gradient boosting']
seuil = r[tr].groupby('Espece').tx_mortalite.median()
out['seuil_alerte'] = out.Espece.map(seuil)
out['alerte_reelle'] = out.tx_mortalite > out.seuil_alerte; out['alerte_prevue'] = out.prevu > out.seuil_alerte
out.to_csv('predictions_2022.csv', index=False)
print(res.round(2)); print(imp.round(3)); print('Exactitude alertes:', (out.alerte_reelle==out.alerte_prevue).mean().round(2))
print(pd.crosstab(out.alerte_reelle, out.alerte_prevue))

# Figures
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
lab = {'taille_moy':'Taille moyenne du troupeau','tx_exploitation':"Taux d'exploitation",'Région':'Région',
       'part_transhumance':'Part en transhumance','tx_natalite':'Taux de natalité','tx_achat':"Taux d'achat",'Espèce':'Espèce'}
f, ax = plt.subplots(figsize=(6.5,3.6)); s = imp.sort_values()
ax.barh([lab.get(i,i) for i in s.index], s.values*100, color='#2E6F95'); ax.set_xlabel('Importance relative (%)')
ax.set_title('Variables déterminantes du taux de mortalité'); ax.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('fig_importance_variables.png', dpi=200); plt.close()

f, ax = plt.subplots(figsize=(5,5)); col = {'Bovins':'#2E6F95','Ovins':'#D9822B','Caprins':'#4C9A2A'}
for e, g in out.groupby('Espece'): ax.scatter(g.tx_mortalite, g.prevu, label=e, color=col[e], s=40)
mx = max(out.tx_mortalite.max(), out.prevu.max())+3; ax.plot([0,mx],[0,mx],'--',color='grey',lw=1)
ax.set_xlabel('Taux de mortalité observé 2022 (%)'); ax.set_ylabel('Taux de mortalité prédit (%)')
ax.set_title('Prédiction 2022 vs observation, par région'); ax.legend(frameon=False); ax.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('fig_predit_vs_observe.png', dpi=200); plt.close()

nat = w[w.Région=='SENEGAL'].copy(); nat = nat[(nat.Année>=2020) & nat.Espece.isin(['Bovins','Ovins','Caprins'])]
nat['tx_mortalite'] = 100*nat.morts/nat.effectif
f, ax = plt.subplots(figsize=(6.5,3.6)); p = nat.pivot(index='Année', columns='Espece', values='tx_mortalite')
p.plot(kind='bar', ax=ax, color=[col[c] for c in p.columns], width=0.75); ax.set_ylabel('Taux de mortalité (%)'); ax.set_xlabel('')
ax.set_title('Taux de mortalité national des ruminants, 2020-2022'); ax.legend(frameon=False); plt.xticks(rotation=0)
ax.spines[['top','right']].set_visible(False); plt.tight_layout(); plt.savefig('fig_mortalite_nationale.png', dpi=200); plt.close()
