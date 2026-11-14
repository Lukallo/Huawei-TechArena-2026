import numpy as np, sys, pandas as pd
sys.path.insert(0, __file__.rsplit('/',1)[0]); from common import *
d = load(); e,u,t,i,y,p = (d[k] for k in 'eutiyp'); nI=d['n_i']
t0=t.min(); h=(t-t0)/3600
df=pd.DataFrame(dict(i=i,h=h,y=y,p=p,e=e,u=u))
it=df.groupby('i').agg(imp=('y','size'),clk=('y','sum'),first=('h','min'),last=('h','max'),mean=('h','mean'))
print(it.describe().round(2))
print('first-seen hour histogram', np.histogram(it['first'],bins=[0,1,6,12,24,36,48,60,72])[0])
print('last-seen hour histogram', np.histogram(it['last'],bins=[0,12,24,36,48,60,66,71,72])[0])
# is order within slate sorted by first-seen / dense id (order of first appearance) / item string?
names=np.array(sorted(d['iid'],key=d['iid'].get))
ne=np.bincount(e); three=ne[e]==3; I3=i[three].reshape(-1,3)
print('P(id0<id1) dense first-appearance id', (I3[:,0]<I3[:,1]).mean(), (I3[:,1]<I3[:,2]).mean())
print('P(name0<name1)', (names[I3[:,0]]<names[I3[:,1]]).mean())
f=it['first'].values; imp=it['imp'].values
print('P(first0<first1)', (f[I3[:,0]]<f[I3[:,1]]).mean(), 'P(imp0>imp1)', (imp[I3[:,0]]>imp[I3[:,1]]).mean(), (imp[I3[:,1]]>imp[I3[:,2]]).mean(), (imp[I3[:,0]]>imp[I3[:,2]]).mean())
# catalogue order
cat=pd.read_csv(D+'catalog.csv'); cpos={k:j for j,k in enumerate(cat.itemID)}
ci=np.array([cpos.get(n,-1) for n in names]); print('in catalogue', (ci>=0).mean())
ok=(ci[I3]>=0).all(1); print('P(catpos0<catpos1)', (ci[I3[ok,0]]<ci[I3[ok,1]]).mean())
vf=np.array([cat.valid_from[c] if c>=0 else -1 for c in ci]); vt=np.array([cat.valid_to[c] if c>=0 else -1 for c in ci])
it['incat']=ci>=0; it['dur']=(vt-vf)/3600; it['ctr']=(it.clk+1)/(it.imp+11)
print(it.groupby('incat')[['imp','ctr']].mean()); print(it[it.incat].groupby(it.dur>=120)[['imp','ctr']].agg(['mean','size']))
# per-position: imp distribution, and per position CTR of item
for k in range(3): print('pos',k,'imp pct', np.percentile(imp[I3[:,k]],[10,50,90]), 'y', y[three].reshape(-1,3)[:,k].mean().round(4))
# pair transitivity proxy: for pairs appearing in both orders
a=np.r_[I3[:,0],I3[:,1],I3[:,0]]; b=np.r_[I3[:,1],I3[:,2],I3[:,2]]
k1=a*nI+b; k2=b*nI+a; s1=set(k1.tolist()); print('pairs',len(s1),'pairs seen in both orders', sum((x in s1) for x in set(k2.tolist())))
# distinct slates & item concentration over time: imp share by day of top items
df['day']=(df.h//24).astype(int); pv=df.pivot_table(index='i',columns='day',values='y',aggfunc='size',fill_value=0); print(pv.corr().round(3)); 
pc=df.pivot_table(index='i',columns='day',values='y',aggfunc='mean'); print('daily ctr corr (items imp>=10/day)'); print(pc[(pv>=10).all(1)].corr().round(3))
print(df.groupby('day').agg(n=('i','size'),items=('i','nunique')))
# hourly impressions per event index
