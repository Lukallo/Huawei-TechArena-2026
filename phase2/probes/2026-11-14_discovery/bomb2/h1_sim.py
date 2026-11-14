"""Pooled-slate simulation on round-1 x_pred. Score per row = w(our item)/sum of w over the pooled distinct items
(MNL listener, conditional on a click). Paired: policy B (re-offer the user's best past-clicked valid item, else A)
minus policy A (top smoothed-CTR valid item). 14 rivals under 5 assumptions; re-click multiplier M swept.
Listener L2: item weight = all-data smoothed CTR (same numbers A ranks on -> winner's curse FAVOURS A: conservative).
Listener L1: A ranks on days 1-2, listener weights = day-3-only smoothed CTR; B uses days 1-2 clicks only."""
import pandas as pd, numpy as np, sys
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
f=pd.read_parquet(D+'feedback_long.parquet'); x=pd.read_parquet(D+'x_pred.parquet'); c=pd.read_parquet(D+'catalog.parquet')
T0=1736121600; PR=0.0834; NR=14; rng=np.random.default_rng(0)
x=x.sample(15000,random_state=0).sort_values('timestamp').reset_index(drop=True)     # 15k rows: enough for SE
items=c.itemID.values; ix={k:i for i,k in enumerate(items)}; vf=c.valid_from.values; vt=c.valid_to.values; NI=len(items)
def sm(df,a=20):
    g=df.groupby('itemID').clicked.agg(['sum','size']); s=np.zeros(NI); n=np.zeros(NI)
    for k,(a1,b1) in zip(g.index,g.values):
        if k in ix: s[ix[k]]=a1; n[ix[k]]=b1
    return s,n,(s+PR*a)/(n+a)
def run(tag,fpol,flis):
    s,n,_=sm(fpol); wl=sm(flis)[2]                       # listener weights
    rank={a:(s+PR*a)/(n+a) for a in (5,10,20,50,100)}; rank['cnt']=s+1e-6*n
    ck=fpol[fpol.clicked==1].groupby('user_id').itemID.apply(lambda v:[ix[i] for i in set(v) if i in ix]).to_dict()
    sk=fpol.groupby('user_id').itemID.apply(lambda v:[ix[i] for i in set(v) if i in ix]).to_dict()
    top50=np.argsort(-rank[20])[:300]
    out=[]
    for M in (1.0,1.5,2.0,3.0):
      res={k:[] for k in ('clones','popular','random','spread50','half_reclick')}; cov=0; us=[]
      r2=np.random.default_rng(1)
      for u,t in zip(x.user_id.values,x.timestamp.values):
        v=(vf<=t)&(t<vt); vi=np.flatnonzero(v)
        def best(key): return vi[np.argmax(key[vi])]
        a=best(rank[20]); mine=[i for i in ck.get(u,[]) if v[i]]
        b=max(mine,key=lambda i:rank[20][i]) if mine else a
        cov+=bool(mine); us.append(u)
        t50=[i for i in top50 if v[i]][:50]; popv=vi[np.argsort(-rank['cnt'][vi])[:14]]
        riv={'clones':[best(rank[k]) for k in (5,10,20,50,100,'cnt')],
             'popular':list(r2.choice(popv,NR)), 'random':list(r2.choice(vi,NR)),
             'spread50':list(r2.choice(t50,NR)),
             'half_reclick':list(r2.choice(t50,NR//2))+([b]*(NR//2) if mine else list(r2.choice(t50,NR//2)))}
        cs=set(ck.get(u,[])); ss=set(sk.get(u,[]))-cs
        def w(i): return wl[i]*(M if i in cs else (0.66 if (i in ss and M>1) else 1.0))
        for k,rv in riv.items():
            sa=set(rv)|{a}; sb=set(rv)|{b}
            res[k].append((w(a)/sum(w(i) for i in sa), w(b)/sum(w(i) for i in sb), len(sa)))
      us=pd.Series(us)
      for k,v in res.items():
        v=np.array(v); d=pd.Series(v[:,1]-v[:,0]).groupby(us.values).mean()
        bs=[d.sample(len(d),replace=True,random_state=i).mean() for i in range(300)]
        print(f'{tag} M={M:.1f} rivals={k:12s} pooled size {v[:,2].mean():5.2f}  A={v[:,0].mean():.4f}  B={v[:,1].mean():.4f}  B-A={d.mean():+.4f} (user-boot SE {np.std(bs):.4f})  rows with own click {cov/len(x):.3f}',flush=True)
day=(f.timestamp-T0)//86400
run('L2[all->all]',f,f)
run('L1[d12->d3]',f[day<2],f[day==2])
