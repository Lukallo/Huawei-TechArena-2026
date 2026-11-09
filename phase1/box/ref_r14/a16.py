import numpy as np, pandas as pd
z=np.load('data/train.npz'); E=np.load('data/eval.npz'); TMP='C:/Users/luka/.claude/jobs/45ccc8eb/tmp/'
ts=z['e_ts']; eu=z['e_user']; ho=z['h_off']; hi=z['h_item']; hts=z['h_ts']; ne=len(ts)
S=np.load(TMP+'S.npy'); C=np.load(TMP+'C.npy')
ev2=np.repeat(np.arange(ne),np.diff(ho))
cl=np.where(C.sum(1)>0,S[np.arange(ne),C.argmax(1)],-1)
H=pd.concat([pd.DataFrame(dict(u=eu[ev2],i=hi,t=hts)),pd.DataFrame(dict(u=eu,i=cl,t=ts))[cl>=0]]).drop_duplicates()
Hc=H.groupby(['u','i']).size().rename('nall').reset_index()
eo=np.argsort(E['r_ev'],kind='stable'); ES=E['r_item'][eo].reshape(-1,10); eeu=E['e_user']; eho=E['h_off']; ehi=E['h_item']
n=len(eeu)
inw=np.zeros((n,10),bool)
for e in range(n):
    inw[e]=np.isin(ES[e],ehi[eho[e]:eho[e+1]])
R=pd.DataFrame(dict(u=np.repeat(eeu,10),i=ES.ravel(),inw=inw.ravel())).merge(Hc,on=['u','i'],how='left')
print('eval rows in-window',R.inw.sum(),'clicked-before out-of-window',(R.nall.notna()&~R.inw).sum())
# also: in train, does total count (nall up to t) beat in-window count? compute per row in train with time-aware counts
