import numpy as np, sys, pandas as pd
sys.path.insert(0, __file__.rsplit('/',1)[0]); from common import *
d = load(); e,u,t,i,y,p = (d[k] for k in 'eutiyp'); nI=d['n_i']
cat=pd.read_csv(D+'catalog.csv'); cpos={k:j for j,k in enumerate(cat.itemID)}
names=np.array(sorted(d['iid'],key=d['iid'].get)); ci=np.array([cpos.get(n,-1) for n in names])
imp=np.bincount(i,minlength=nI); clk=np.bincount(i,weights=y,minlength=nI)
C=len(cat); cimp=np.zeros(C); cclk=np.zeros(C); ok=ci>=0; cimp[ci[ok]]=imp[ok]; cclk[ci[ok]]=clk[ok]
cat['imp']=cimp; cat['clk']=cclk; cat['dur']=(cat.valid_to-cat.valid_from)/3600; cat['vf']=(cat.valid_from-cat.valid_from.min())/3600
b=pd.cut(np.arange(C),20)
print(cat.groupby(b).agg(imp=('imp','mean'),zero=('imp',lambda x:(x==0).mean()),ctr=('clk','sum'),n=('imp','sum'),dur=('dur','mean'),vf=('vf','mean')).assign(ctr=lambda x:(x.ctr/x.n).round(4)).round(2).to_string())
print('names sorted in catalogue?', (cat.itemID.values[1:]>cat.itemID.values[:-1]).mean())
print(cat.head(12).to_string()); print(cat.tail(8).to_string())
# autocorrelation of CTR residual along catalogue order (items with imp>=20)
m=cat.imp>=20; r=((cat.clk-cat.imp*cclk.sum()/cimp.sum())/np.sqrt(cat.imp.clip(1))).values
for lag in (1,2,5,10,50,200):
    a=r[:-lag]; bb=r[lag:]; mm=(m.values[:-lag]&m.values[lag:]); print('lag',lag,'corr z-resid', np.corrcoef(a[mm],bb[mm])[0,1].round(4), mm.sum())
# overdispersion: true appeal variance. var(clk) vs binomial
pbar=cclk.sum()/cimp.sum(); mm=cat.imp>=20; z=r[mm]/np.sqrt(pbar*(1-pbar)); print('var of z (1 = no item effect):', z.var().round(3))
# unseen catalogue items
print('unseen catalogue items', (cat.imp==0).sum(), 'of which valid_from>min', ((cat.imp==0)&(cat.vf>0)).sum(), 'vf>0 total', (cat.vf>0).sum(), 'short dur total', (cat.dur<120).sum(), 'short & vf==0', ((cat.dur<120)&(cat.vf==0)).sum())
print(cat[cat.vf>0].imp.describe())
