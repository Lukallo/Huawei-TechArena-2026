import pandas as pd, numpy as np
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
def load(q=0.8):
    f=pd.read_parquet(D+'feedback_long.parquet')
    c=pd.read_csv(D+'catalog.csv')
    items=pd.Index(sorted(set(f.itemID)|set(c.itemID)))
    f['i']=items.get_indexer(f.itemID); f['u']=f.user_id.astype('category').cat.codes
    et=f.groupby('event_id').timestamp.first()
    tcut=np.quantile(et.values,q)
    f['tr']=f.timestamp<tcut
    return f,c,items,tcut
def slates(f):
    """clicked slates as list of (user, items array, clicked index)"""
    g=f[f.groupby('event_id').clicked.transform('sum')>0]
    out=[]
    for eid,d in g.groupby('event_id',sort=False):
        out.append((d.u.iat[0], d.i.values, int(np.argmax(d.clicked.values)), d.timestamp.iat[0]))
    return out
def eval_scores(S, sl, rng, B=200):
    """S: item score vector; sl: held-out clicked slates. slate_acc (random ties) + within-slate AUC, user bootstrap SE.
    returns per-slate arrays too for paired comparisons."""
    acc=np.empty(len(sl)); auc=np.empty(len(sl)); users=np.empty(len(sl),int)
    for k,(u,it,ci,t) in enumerate(sl):
        s=S[it]; m=s.max(); top=np.flatnonzero(s==m)
        acc[k]=(ci in top)/len(top)
        o=np.delete(s,ci)
        auc[k]=np.mean((s[ci]>o)+0.5*(s[ci]==o)) if len(o) else np.nan
        users[k]=u
    return acc,auc,users
def boot_diff(a,b,users,B=500,seed=0):
    """paired user-bootstrap of mean(a-b), nan-aware"""
    rng=np.random.default_rng(seed)
    d=a-b; ok=~np.isnan(d); d=d[ok]; us=users[ok]
    uq,inv=np.unique(us,return_inverse=True)
    sums=np.bincount(inv,weights=d,minlength=len(uq)); cnt=np.bincount(inv,minlength=len(uq))
    bs=[]
    for _ in range(B):
        w=rng.multinomial(len(uq),np.ones(len(uq))/len(uq)) if False else np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq))
        bs.append((w*sums).sum()/(w*cnt).sum())
    return d.mean(), np.std(bs)
