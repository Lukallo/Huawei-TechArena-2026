import hashlib, numpy as np, pandas as pd
from scipy.special import gammaln
L = pd.read_csv("C:/ta/data/r2lab/phase-2-round-2-labels.csv.gz")
G1, CUT = 1736380800, 1736812800
L = L.sort_values(["user_id","timestamp","event_id"])
ev = L.groupby("event_id", sort=False).agg(u=("user_id","first"), t=("timestamp","first"), items=("itemID",list), cl=("clicked",list)).reset_index()
ev["c"] = [next((i for i,x in zip(a,b) if x), None) for a,b in zip(ev["items"],ev.cl)]
ev = ev.sort_values(["u","t","event_id"])
U = {}  # per user: state
info = {}; post = []  # post: (u, items, c)
pool_n = pool_k = 0
for u,g in ev.groupby("u", sort=False):
    n={}; k={}; lt={}; last=None; r1n=r1k=0
    for t,items,c in zip(g.t,g["items"],g.c):
        if t>=CUT:
            post.append((u,items,c)); continue
        sl=set(items)
        for i in sl:
            if i in lt:
                n[i]=n.get(i,0)+1; pool_n+=1
                if c==i: k[i]=k.get(i,0)+1; pool_k+=1
        if t>=G1 and last is not None and last in sl:
            r1n+=1; r1k+=(c==last)
        if c is not None: lt[c]=t; last=c
    if last is None: continue
    ordr=sorted(lt,key=lambda i:(lt[i]),reverse=True)
    info[u]=dict(L=last,n=n,k=k,lt=lt,ord=ordr,r1n=r1n,r1k=r1k)
mu=pool_k/pool_n
pairs=np.array([(info[u]["n"].get(i,0),info[u]["k"].get(i,0)) for u in info for i in info[u]["lt"]])
pairs=pairs[pairs[:,0]>0]
def ll(kap):
    a=kap*mu;b=kap*(1-mu);n=pairs[:,0];k=pairs[:,1]
    return (gammaln(a+k)+gammaln(b+n-k)-gammaln(a+b+n)-gammaln(a)-gammaln(b)+gammaln(a+b)).sum()
grid=range(1,201); kap=max(grid,key=ll)
print("mu",mu,"kappa",kap,"user-items n>0",len(pairs))
for u,d in info.items():
    best=None;bp=-1
    for i in d["ord"]:  # most recent first, strict > keeps recent on ties
        p=(d["k"].get(i,0)+kap*mu)/(d["n"].get(i,0)+kap)
        if p>bp+1e-12: bp=p;best=i
    d["EB"]=best
print("users",len(info),"EB differs",sum(d["EB"]!=d["L"] for d in info.values()))
rows=[]
for u,items,c in post:
    if u not in info: continue
    d=info[u]; s=set(items)
    rows.append((u,c is not None,d["L"] in s,c==d["L"],d["EB"] in s,c==d["EB"],d["EB"]!=d["L"]))
R=pd.DataFrame(rows,columns="u cl Lon cL EBon cEB diff".split())
S=R[R.cl]
print("scored clicked events",len(S),"differing-user scored events",int(S["diff"].sum()),"of which EB on slate",int((S["diff"]&S.EBon).sum()),"L on slate",int((S["diff"]&S.Lon).sum()))
def stat(x):
    a=x[x.Lon]; b=x[x.EBon]
    return b.cEB.sum()/max(len(b),1)-a.cL.sum()/max(len(a),1), a.cL.sum()/max(len(a),1), b.cEB.sum()/max(len(b),1)
d,l,e=stat(S); print(f"L {100*l:.2f}  EB {100*e:.2f}  EB-L {100*d:+.3f} pts")
us=S.u.unique(); gi=S.groupby("u").indices; rng=np.random.default_rng(0)
bs=[stat(S.iloc[np.concatenate([gi[x] for x in rng.choice(us,len(us))])])[0] for _ in range(200)]
se=np.std(bs); print(f"SE {100*se:.3f} z {d/se:.2f}")
h=S.u.map(lambda x:int(hashlib.md5(x.encode()).hexdigest(),16)%2 if isinstance(x,str) else int(hashlib.md5(str(x).encode()).hexdigest(),16)%2)
print("halves",[round(100*stat(S[h==q])[0],3) for q in (0,1)])
# differing-only
D=S[S["diff"]]
if len(D): dd=stat(D); print("differing users only: EB-L pts",100*dd[0],"L",100*dd[1],"EB",100*dd[2])
# repeater
f=pd.DataFrame([(u,d["r1n"],d["r1k"]/d["r1n"] if d["r1n"] else np.nan) for u,d in info.items()],columns=["u","n","r"]).query("n>=5")
med=f.r.median(); print("repeater users",len(f),"median",med)
hi=set(f[f.r>med].u); lo=set(f[f.r<=med].u)
A=R[R.Lon&R.u.isin(hi|lo)].copy()
def rates(A,hs):
    a=A[A.u.isin(hs)]; return a.cL.mean(),len(a)
def diff(A,H):
    a=A[A.u.isin(H)];b=A[~A.u.isin(H)]; return a.cL.mean()-b.cL.mean()
r1=rates(A,hi);r0=rates(A,lo)
ug=A.u.unique(); gi=A.groupby("u").indices
def bsd(H): return np.std([diff(A.iloc[np.concatenate([gi[x] for x in rng.choice(ug,len(ug))])],H) for _ in range(200)])
sd=bsd(hi)
bh=[A[A.u.isin(hi)].iloc[np.concatenate([A[A.u.isin(hi)].groupby("u").indices[x] for x in rng.choice(list(hi&set(ug)),len(hi&set(ug)))])].cL.mean() for _ in range(100)]
print(f"high {100*r1[0]:.2f} (n{r1[1]})  low {100*r0[0]:.2f} (n{r0[1]})  diff {100*(r1[0]-r0[0]):+.2f} +- {100*sd:.2f}")
fu=np.array(sorted(hi|lo),dtype=object); nh=len(hi); cd=[]
for _ in range(200):
    p=rng.permutation(len(fu)); cd.append(diff(A,set(fu[p[:nh]])))
print(f"shuffled control diff mean {100*np.mean(cd):+.2f} sd {100*np.std(cd):.2f}")
