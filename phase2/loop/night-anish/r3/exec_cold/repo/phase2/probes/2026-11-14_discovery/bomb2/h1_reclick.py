"""H1: persistent user x item affinity. Within CLICKED slates, how often is a previously-clicked / previously-skipped
item the chosen one, vs the item-CTR expectation? Leak-free: 'prior' = strictly earlier events of the same user;
item weight = leave-one-event-out smoothed CTR."""
import pandas as pd, numpy as np
from scipy.optimize import minimize
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
f=pd.read_parquet(D+'feedback_long.parquet')
f=f.sort_values(['user_id','timestamp','event_id']).reset_index(drop=True)
g=f.groupby(['user_id','itemID'])
f['k']=g.cumcount(); f['pc']=g.clicked.cumsum()-f.clicked
f['lastt']=g.timestamp.shift(); f['gap_h']=(f.timestamp-f.lastt)/3600
it=f.groupby('itemID').clicked.agg(['sum','size']); f=f.join(it,on='itemID')
PR=0.0834; A=20
f['w']=(f['sum']-f.clicked+PR*A)/(f['size']-1+A)       # leave-one-out smoothed CTR
f['rc']=(f.pc>0).astype(int); f['sk']=((f.k>0)&(f.pc==0)).astype(int)
f['anyc']=f.groupby('event_id').clicked.transform('max'); f['n']=f.groupby('event_id').clicked.transform('size')
s=f[(f.anyc==1)&(f.n>=2)].copy()
print('clicked slates',s.event_id.nunique())
for nm in ['rc','sk']:
    e=s[s.groupby('event_id')[nm].transform('sum')==1]
    t=e[e[nm]==1]; e=e.assign(sh=e.w/e.groupby('event_id').w.transform('sum'))
    exp=e[e[nm]==1].sh.mean(); p=t.clicked.mean(); n=len(t)
    # user bootstrap
    us=t.user_id.unique(); rng=np.random.default_rng(0); gb=t.groupby('user_id').clicked.agg(['sum','size']);
    bs=[ (lambda b:(b['sum'].sum()/b['size'].sum()))(gb.sample(len(gb),replace=True,random_state=i)) for i in range(500)]
    print(f'{nm}: clicked slates with exactly one such item n={n}  P(chosen=it)={p:.3f} (user-boot SE {np.std(bs):.3f})  expected from item CTR={exp:.3f}  chance={ (1/e.groupby("event_id").size()).mean():.3f}')
    if nm=='rc':
        print('  by gap since last exposure (h):'); print(t.groupby(pd.cut(t.gap_h,[0,6,24,48,72])).clicked.agg(['mean','size']))
# conditional logit with offset log w : u = log w + b1*rc + b2*sk + b3*log w (calibration)
s['lw']=np.log(s.w); eid=pd.factorize(s.event_id)[0]; ne=eid.max()+1
X=s[['rc','sk','lw']].values.astype(float); y=s.clicked.values
def nll(b,X=X,eid=eid,y=y,ne=ne):
    u=X@b; m=np.zeros(ne); np.maximum.at(m,eid,u) if False else None
    eu=np.exp(u-u.max()); den=np.bincount(eid,eu,ne)
    return -(np.log(eu[y==1])-np.log(den[eid[y==1]])).sum()
r=minimize(nll,np.array([0,0,1.0]),method='BFGS'); b=r.x; se=np.sqrt(np.diag(r.hess_inv))
print('cond. logit  b_reclick=%.3f (se %.3f) mult=%.2f | b_skip=%.3f (se %.3f) mult=%.2f | b_logw=%.3f (se %.3f)'%(b[0],se[0],np.exp(b[0]),b[1],se[1],np.exp(b[1]),b[2],se[2]))
# time-split replication: fit on first 2 days, check on day 3
T0=1736121600
for lo,hi,nm in [(0,2,'days1-2'),(2,3,'day3')]:
    m=((s.timestamp-T0)//86400>=lo)&((s.timestamp-T0)//86400<hi); e2,ne2=pd.factorize(s.event_id[m])[0],s.event_id[m].nunique()
    r2=minimize(nll,np.array([0,0,1.0]),args=(X[m.values],e2,y[m.values],ne2),method='BFGS'); print(nm,'b=',r2.x.round(3),'se=',np.sqrt(np.diag(r2.hess_inv)).round(3), 'n rc imps',int(X[m.values][:,0].sum()))
# shuffled control: permute user ids across events (same timestamps order) -> rc should vanish
rng=np.random.default_rng(1); ev=f[['event_id','user_id']].drop_duplicates('event_id'); ev['u2']=rng.permutation(ev.user_id.values)
h=f.drop(columns=['k','pc']).merge(ev[['event_id','u2']],on='event_id').sort_values(['u2','timestamp','event_id'])
g2=h.groupby(['u2','itemID']); h['k']=g2.cumcount(); h['pc']=g2.clicked.cumsum()-h.clicked
h=h[(h.anyc==1)&(h.n>=2)]; t=h[h.pc>0]; t2=h[(h.k>0)&(h.pc==0)]
print('shuffled-user control: P(chosen | "prior-clicked")=%.3f n=%d ; P(chosen | "prior-skipped")=%.3f n=%d'%(t.clicked.mean(),len(t),t2.clicked.mean(),len(t2)))
# how many x_pred rows can use this
x=pd.read_parquet(D+'x_pred.parquet'); c=pd.read_parquet(D+'catalog.parquet').set_index('itemID')
ck=f[f.clicked==1][['user_id','itemID','w']].drop_duplicates(['user_id','itemID']).join(c,on='itemID',how='inner')
m=x.merge(ck,on='user_id'); m=m[(m.valid_from<=m.timestamp)&(m.timestamp<m.valid_to)]
cov=m.groupby('rowid').agg(nc=('itemID','size'),wmax=('w','max'))
print('x_pred rows with >=1 own past-clicked item valid at row time: %.3f ; mean #valid clicked items %.2f ; mean best-clicked item smoothed CTR %.3f'%(len(cov)/len(x),cov.nc.mean(),cov.wmax.mean()))
