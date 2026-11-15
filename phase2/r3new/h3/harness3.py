"""Round-3 replay harness (random logging slates => unbiased). Fit on feedback before day 2, test on day-2 events.
picks CSV: event_id,itemID = the item a policy would offer that user at that event's time (using history < day 2 only).
value = clicks on the pick / events where the pick was among the shown items. Paired diff vs a reference picks file
on events where BOTH matched is not possible (different matches), so we report each value with user-bootstrap SE and
the difference of values with a joint bootstrap.  Usage: harness3.py ref.csv cand1.csv [cand2.csv ...]"""
import sys, hashlib, numpy as np, pandas as pd
D="C:/Users/luka/Documents/Huawei/phase-2-round-3-input/"
fb=pd.read_parquet(D+"feedback_long.parquet")
t0=fb.timestamp.min(); T2=t0+2*86400
te=None
def val(f):
    global te
    p=pd.read_csv(f,dtype=str)
    te_=fb[fb.event_id.isin(set(p.event_id))]
    m=te_.merge(p.rename(columns={"itemID":"pick"}),on="event_id")
    m=m[m.itemID==m.pick]
    return m.groupby("user_id").clicked.agg(["sum","size"])
R=[(f,val(f)) for f in sys.argv[1:]]
users=sorted(set().union(*[set(g.index) for _,g in R])); ui={u:i for i,u in enumerate(users)}
rng=np.random.default_rng(0); B=300; idx=rng.integers(0,len(users),(B,len(users)))
arr=[]
for f,g in R:
    a=np.zeros((len(users),2)); a[[ui[u] for u in g.index]]=g.to_numpy(); arr.append(a)
ref=arr[0]; rb=ref[idx].sum(1); rv=rb[:,0]/rb[:,1]
for (f,g),a in zip(R,arr):
    v=a[:,0].sum()/a[:,1].sum(); b=a[idx].sum(1); bv=b[:,0]/b[:,1]
    h=np.array([int(hashlib.md5(u.encode()).hexdigest(),16)%2 for u in users])
    hv=[a[h==k,0].sum()/max(a[h==k,1].sum(),1) for k in (0,1)]
    print(f"{f.replace(chr(92),'/').split('/')[-1]:30s} CTR when shown {100*v:6.3f}%  (SE {100*bv.std():.3f})  matches {int(a[:,1].sum()):6d}  halves {100*hv[0]:.3f}/{100*hv[1]:.3f}  diff vs ref {100*(v-rv.mean()+ (rv.mean()-ref[:,0].sum()/ref[:,1].sum())):+.3f} (SE {100*(bv-rv).std():.3f})")
