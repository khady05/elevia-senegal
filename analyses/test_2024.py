import pandas as pd,numpy as np,glob,warnings;warnings.filterwarnings('ignore')
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error,r2_score
from scipy.stats import spearmanr
d=pd.read_csv('EAA_2024_flux_et_effectifs.csv'); d=d[d.espece.isin(['Bovins','Ovins','Caprins'])&(d.Date==2024)&(d.region!='SENEGAL')]
k={"Nombre moyen d'animaux morts par ménage éleveur (tous ménages éleveurs confondus)":'m',"Nombre moyen d'animaux par ménage éleveur (tous ménages éleveurs confondus)":'a',
"Nombre moyen d'animaux nés vivants par ménage éleveur (tous ménages éleveurs confondus)":'n',"Nombre moyen de femelles par ménage éleveur (tous ménages éleveurs confondus)":'f',
"Nombre moyen d'animaux vendus par ménage éleveur (tous ménages éleveurs confondus)":'v',"Nombre moyen d'animaux abattus pour la viande par ménage éleveur (tous ménages éleveurs confondus)":'ab'}
d=d[d.indicateur.isin(k)]; d['k']=d.indicateur.map(k)
w=d.pivot_table(index=['region','espece'],columns='k',values='Value').reset_index()
w=w.rename(columns={'region':'Région','espece':'Espece'})
w['tx_mortalite']=100*w.m/w.a; w['tx_natalite']=100*w.n/w.f; w['tx_exploitation']=100*(w.v.fillna(0)+w.ab.fillna(0))/w.a; w['taille_moy']=w.a
w=w[w.tx_mortalite.notna()]
p=pd.read_csv('panel_ruminants_2020_2022.csv')
res=[]
for name,feats in [('5 variables (transhumance, achat imputés)',['tx_natalite','tx_exploitation','part_transhumance','tx_achat','taille_moy']),('3 variables disponibles en 2024',['tx_natalite','tx_exploitation','taille_moy'])]:
    allr=pd.concat([p.assign(s='tr'),w.assign(s='te')],ignore_index=True)
    X=pd.get_dummies(allr[[f for f in feats]+['Espece','Région']],columns=['Espece','Région'],dtype=float)
    med=p[feats].median(); X[feats]=X[feats].fillna(med)
    tr=allr.s=='tr'; te=allr.s=='te'; y=allr.tx_mortalite
    X_train,y_train=X[tr],y[tr]   # apprentissage : 2020-2022
    X_test,y_test=X[te],y[te]     # test : 2024
    for mn,mo in [('Référence',DummyRegressor()),('Régression linéaire',LinearRegression()),('Gradient boosting',GradientBoostingRegressor(n_estimators=300,max_depth=2,learning_rate=0.05,random_state=42))]:
        mo.fit(X_train,y_train); y_pred=mo.predict(X_test)
        res.append([name,mn,mean_absolute_error(y_test,y_pred),r2_score(y_test,y_pred),spearmanr(y_test,y_pred)[0]])
        if mn=='Gradient boosting' and name.startswith('3'):
            out=allr[te][['Région','Espece','tx_mortalite']].copy(); out['prevu']=y_pred
            thr=p.groupby('Espece').tx_mortalite.median(); out['seuil']=out.Espece.map(thr)
            acc=((out.tx_mortalite>out.seuil)==(out.prevu>out.seuil)).mean(); print('alert acc 2024',round(acc,2),len(out)); out.to_csv('pred2024.csv',index=False)
r=pd.DataFrame(res,columns=['Spécification','Modèle','MAE','R2','Spearman']); print(r.round(2).to_string()); r.to_csv('res2024.csv',index=False)
print(len(w))
