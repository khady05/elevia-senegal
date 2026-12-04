import pandas as pd, numpy as np
from scipy.stats import spearmanr, pearsonr
d=pd.read_csv('EAA_2021_couts_et_revenus.csv')
short={"La valeur de la production d'élevage issue de la vente de bétail":'vente_betail',
"La valeur de la production d'élevage issue de la vente de volaille":'vente_volaille',
"La valeur de la production de viande de bétail":'viande_betail',"La valeur de la production de viande de volaille":'viande_volaille',
"Couts global liées des activités d’élevage":'charges',"Valeur de la production d'oeuf":'oeufs',"La valeur de la production de miel":'miel',
"Couts de la main d’œuvre liés aux activités d’élevage":'mo',"La valeur de la production de lait":'lait',
"valeurs des autres productions animales (cuirs, peaux, cornes etc.)":'autres'}
d['k']=d.indicateur.map(short)
w=d.pivot_table(index=['region','type-de-producteur'],columns='k',values='Value',aggfunc='sum').fillna(0).reset_index()
prod=['vente_betail','vente_volaille','viande_betail','viande_volaille','oeufs','miel','lait','autres']
w['produit']=w[prod].sum(1); w['marge']=w.produit-w.charges
w['tx_marge']=100*w.marge/w.produit; w['ratio']=w.produit/w.charges
w['part_betail']=100*(w.vente_betail+w.viande_betail)/w.produit; w['part_mo']=100*w.mo/w.charges
pd.set_option('display.width',250)
print(w[w.region=='SENEGAL'][['type-de-producteur','produit','charges','marge','tx_marge','ratio','part_betail','part_mo']].round(1).to_string())
t=w[(w['type-de-producteur']=='Tous les producteurs confondus')&(w.region!='SENEGAL')].copy()
print(t[['region','produit','charges','marge','tx_marge','ratio','part_betail','part_mo']].sort_values('tx_marge').round(1).to_string())
p=pd.read_csv('panel_ruminants_2020_2022.csv')
p21=p[p.Année==2021].groupby('Région').agg(morts=('morts','sum'),eff=('effectif','sum'),vend=('vendus','sum'),ab=('abattus','sum')).reset_index()
p21['mort21']=100*p21.morts/p21.eff; p21['expl21']=100*(p21.vend.fillna(0)+p21.ab.fillna(0))/p21.eff
m=t.merge(p21,left_on='region',right_on='Région')
print(m[['region','mort21','expl21','tx_marge','ratio']].round(1).to_string())
for a,b in [('mort21','tx_marge'),('mort21','ratio'),('expl21','tx_marge')]:
    r,pv=spearmanr(m[a],m[b]); print(a,b,'spearman',round(r,2),'p',round(pv,3),'n',len(m))
w.to_csv('eco_2021.csv',index=False); m.to_csv('eco_mort_2021.csv',index=False)
