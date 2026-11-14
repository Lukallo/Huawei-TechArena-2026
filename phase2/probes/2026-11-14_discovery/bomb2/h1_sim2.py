"""Hedged policy B': offer the user's best past-clicked valid item only when M_assumed * w(clicked) > w(top CTR item),
else the top item. Listener L2 (all-data smoothed CTR, A=20; calibrated by h1_cal.py). True M swept. 8k x_pred rows."""
import pandas as pd, numpy as np
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
f=pd.read_parquet(D+'feedback_long.parquet'); x=pd.read_parquet(D+'x_pred.parquet'); c=pd.read_parquet(D+'catalog.parquet')
PR=0.0834; NR=14
x=x.sample(8000,random_state=0).reset_index(drop=True)
items=c.itemID.values; ix={k:i for i,k in enumerate(items)}; vf=c.valid_from.values; vt=c.valid_to.values; NI=len(items)
g=f.groupby('itemID').clicked.agg(['sum','size']); s=np.zeros(NI); n=np.zeros(NI)
for k,(a1,b1) in zip(g.index,g.values):
    if k in ix: s[ix[k]]=a1; n[ix[k]]=b1
rank={a:(s+PR*a)/(n+a) for a in (5,10,20,50,100)}; rank['cnt']=s+1e-6*n; wl=rank[20]
ck=f[f.clicked==1].groupby('user_id').itemID.apply(lambda v:[ix[i] for i in set(v) if i in ix]).to_dict()
top=np.argsort(-wl)[:300]
for MA in (2.0,2.5):
  for M in (1.0,1.5,2.0,3.0):
    res={k:[] for k in ('clones','popular','random','spread50','half_reclick')}; us=[]; sw=0; r2=np.random.default_rng(1)
    for u,t in zip(x.user_id.values,x.timestamp.values):
        v=(vf<=t)&(t<vt); vi=np.flatnonzero(v); best=lambda key: vi[np.argmax(key[vi])]
        a=best(wl); mine=[i for i in ck.get(u,[]) if v[i]]; bc=max(mine,key=lambda i:wl[i]) if mine else a
        b=bc if (mine and MA*wl[bc]>wl[a]) else a; sw+=(b!=a); us.append(u)
        t50=[i for i in top if v[i]][:50]; popv=vi[np.argsort(-rank['cnt'][vi])[:14]]
        riv={'clones':[best(rank[k]) for k in (5,10,20,50,100,'cnt')],'popular':list(r2.choice(popv,NR)),'random':list(r2.choice(vi,NR)),
             'spread50':list(r2.choice(t50,NR)),'half_reclick':list(r2.choice(t50,NR//2))+([bc]*(NR//2) if mine else list(r2.choice(t50,NR//2)))}
        cs=set(ck.get(u,[])); w=lambda i: wl[i]*(M if i in cs else 1.0)
        for k,rv in riv.items():
            sa=set(rv)|{a}; sb=set(rv)|{b}; res[k].append((w(a)/sum(map(w,sa)), w(b)/sum(map(w,sb))))
    us=np.array(us); o=[]
    for k,vv in res.items():
        vv=np.array(vv); d=pd.Series(vv[:,1]-vv[:,0]).groupby(us).mean(); bs=[d.sample(len(d),replace=True,random_state=i).mean() for i in range(200)]
        o.append(f'{k} {d.mean():+.4f}±{np.std(bs):.4f}')
    print(f'M_assumed={MA} true M={M}: rows switched {sw/len(x):.3f} | B\'-A: '+' | '.join(o),flush=True)
