import hashlib, numpy as np, pandas as pd
from collections import defaultdict
L = pd.read_csv("C:/ta/data/r2lab/phase-2-round-2-labels.csv.gz")
G1, CUT = 1736380800, 1736812800
L = L.sort_values(["user_id","timestamp","event_id"])
ev = L.groupby("event_id", sort=False).agg(u=("user_id","first"), t=("timestamp","first"), items=("itemID",list), cl=("clicked",list)).reset_index()
ev["c"] = [next((i for i,x in zip(a,b) if x), None) for a,b in zip(ev["items"],ev.cl)]
ev = ev.sort_values(["u","t","event_id"]).reset_index(drop=True)
def rank(mask):
    sh=defaultdict(int); ck=defaultdict(int)
    for t,items,c in zip(ev.t,ev["items"],ev.c):
        if mask(t):
            for i in items: sh[i]+=1
            if c is not None: ck[c]+=1
    p0=sum(ck.values())/sum(sh.values())
    ctr={i:(ck[i]+50*p0)/(sh[i]+50) for i in sh}
    return ctr, sorted(ctr,key=ctr.get,reverse=True)
ctr1,rk1=rank(lambda t:t<G1); ctr2,rk2=rank(lambda t:t<CUT)
def share(ctr,mask):
    s={}
    for u,g in ev.groupby("u",sort=False):
        n=h=0
        for t,items,c in zip(g.t,g["items"],g.c):
            if mask(t) and c is not None:
                n+=1; h+= c==max(items,key=lambda i:ctr.get(i,0))
        if n: s[u]=h/n
    return s
def foll(s):
    med=np.median(list(s.values())); return {u:v>med for u,v in s.items()}
f1=foll(share(ctr1,lambda t:t<G1)); f2=foll(share(ctr2,lambda t:t<CUT))
print("follower share1",np.mean(list(f1.values())),"share2",np.mean(list(f2.values())))
rows1=[]; pol={}
for u,g in ev.groupby("u",sort=False):
    last=None; m=0; clicked=set()
    for t,items,c in zip(g.t,g["items"],g.c):
        sl=set(items)
        if G1<=t<CUT and last is not None:
            top=next((i for i in rk1 if i not in clicked),None)
            rows1.append((u,f1.get(u,False),min(m,5),last in sl,c==last,top in sl,c==top))
        if last is not None and last in sl and c!=last and t<CUT: m+=1
        if c is not None and t<CUT:
            if c!=last: m=0
            last=c; clicked.add(c)
        # note m reset on any click of L too (shows after last click)
        if t>=CUT: break
    if last is not None:
        top=next((i for i in rk2 if i not in clicked),None); pol[u]=(last,m,top)
R=pd.DataFrame(rows1,columns="u f m Lon cL Ton cT".split())
print("rows",len(R))
tab=[]
for fv in (True,False):
    for mb in range(6):
        d=R[(R.f==fv)&(R.m==mb)]; a=d[d.Lon]; b=d[d.Ton]
        print(f"follower={fv} m={mb} P(L)={100*a.cL.mean():.2f} (n{len(a)})  P(TOP)={100*b.cT.mean():.2f} (n{len(b)})")
        if fv: tab.append((mb,b.cT.mean(),a.cL.mean()))
cand=[mb for mb,t,l in tab if t>l]
if not cand: print("no m*"); raise SystemExit
ms=min(cand); print("m*",ms)
g2=ev[(ev.t>=CUT)&ev.c.notna()]
rec=[]
for u,items,c in zip(g2.u,g2["items"],g2.c):
    if u not in pol: continue
    l,m,top=pol[u]; sl=set(items)
    use=f2.get(u,False) and m>=ms
    pk=top if use else l
    rec.append((u,l in sl,c==l,pk in sl,c==pk,pk!=l and (l in sl or pk in sl)))
D=pd.DataFrame(rec,columns="u aon aw bon bw diff".split())
us=sorted(D.u.unique()); ix={x:i for i,x in enumerate(us)}
g=D.groupby("u").apply(lambda d:pd.Series([ (d.aon&d.aw).sum(),d.aon.sum(),(d.bon&d.bw).sum(),d.bon.sum()]),include_groups=False).reindex(us).to_numpy()
r=lambda z:z[:,2].sum()/z[:,3].sum()-z[:,0].sum()/z[:,1].sum()
d=r(g); rng=np.random.default_rng(0)
se=np.std([r(g[rng.integers(0,len(us),len(us))]) for _ in range(200)])
h=np.array([int(hashlib.md5(str(x).encode()).hexdigest(),16)%2 for x in us])
print(f"always-L {100*g[:,0].sum()/g[:,1].sum():.2f} policy {100*g[:,2].sum()/g[:,3].sum():.2f} diff {100*d:+.2f}+-{100*se:.2f} z {d/se:.1f} halves {[round(100*r(g[h==q]),2) for q in (0,1)]} differing {int(D['diff'].sum())} scored {len(D)}")
