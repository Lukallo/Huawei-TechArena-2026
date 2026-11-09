import numpy as np, pandas as pd
TMP='C:/Users/luka/.claude/jobs/45ccc8eb/tmp/'
z=np.load('data/train.npz'); eu=z['e_user']; ts=z['e_ts']
S=np.load(TMP+'S.npy'); l=np.load(TMP+'explab20.npy'); K=20
L=l[S]; Hc=np.zeros((len(eu),K)); 
for j in range(10): Hc[np.arange(len(eu)),L[:,j]]+=1
n=np.bincount(eu); big=n[eu]>=30
df=pd.DataFrame(Hc[big]); df['u']=eu[big]
g=df.groupby('u')
mu=g.transform('mean').values; var_obs=((Hc[big]-mu)**2).mean(0)
p=mu/10; var_mult=(10*p*(1-p)).mean(0)
print('obs var / multinomial var per group', np.round(var_obs/var_mult,3))
# time autocorrelation: consecutive events' slate group overlap vs random pair same user
d=pd.DataFrame(dict(u=eu,ts=ts,ev=np.arange(len(eu)))).sort_values(['u','ts'])
e1=d.ev.values[:-1]; e2=d.ev.values[1:]; same=d.u.values[:-1]==d.u.values[1:]; e1=e1[same]; e2=e2[same]
gap=(ts[e2]-ts[e1])/3600
ov=(np.minimum(Hc[e1],Hc[e2])).sum(1)
for lo,hi in [(0,0.1),(0.1,1),(1,6),(6,24),(24,1e9)]:
    m=(gap>lo)&(gap<=hi); print('gap',lo,hi,'group overlap consecutive',ov[m].mean().round(3), m.sum())
# random pair from same user far apart
