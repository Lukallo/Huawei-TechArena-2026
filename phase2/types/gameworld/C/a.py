import hashlib, numpy as np, pandas as pd
L = pd.read_csv("C:/ta/data/r2lab/phase-2-round-2-labels.csv.gz").sort_values(["user_id","timestamp","event_id"])
G1,G2=1736380800,1736812800
ev=L.groupby("event_id",sort=False).agg(u=("user_id","first"),t=("timestamp","first"),items=("itemID",list),cl=("clicked",list)).reset_index()
ev["c"]=[next((i for i,x in zip(a,b) if x),None) for a,b in zip(ev["items"],ev.cl)]
ev=ev.sort_values(["u","t","event_id"]).reset_index(drop=True)
def build(start,end):
    rows=[]
    for u,g in ev.groupby("u",sort=False):
        h=g[g.t<start]; cur=g[(g.t>=start)&(g.t<end)]
        if len(cur)==0: continue
        cnt={};shows={};lt={}
        for t,it,c in zip(h.t,h["items"],h.c):
            for i in it: shows[i]=shows.get(i,0)+1
            if c is not None: cnt[c]=cnt.get(c,0)+1; lt[c]=t
        rows.append((u,cnt,shows,lt,cur))
    return rows
def run(start,end):
    R=build(start,end)
    hs=ev[ev.t<start]; p0=hs.c.notna().sum()/max(1,sum(len(x) for x in hs["items"]))*1.0
    out=[]
    for u,cnt,shows,lt,cur in R:
        if not cnt: continue
        Lc=max(lt,key=lt.get); MC=max(cnt,key=lambda i:(cnt[i],lt[i]))
        cand=[i for i in shows if i not in cnt]
        TOP=max(cand,key=lambda i:(0+50*p0)/(shows[i]+50)) if False else None
        # smoothed CTR over never-clicked items = 50*p0/(shows+50): highest = fewest shows
        if cand: TOP=min(cand,key=lambda i:shows[i])
        for k,(it,c) in enumerate(zip(cur["items"],cur.c)):
            s=set(it)
            for nm,x in (("L",Lc),("MC",MC),("TOP",TOP)):
                if x is not None and x in s: out.append((u,k,nm,c==x,c is not None))
    return pd.DataFrame(out,columns="u k X hit clk".split())
def boot(d,f,n=200):
    us=d.u.unique(); gi=d.groupby("u").indices; r=np.random.default_rng(0)
    return np.std([f(d.iloc[np.concatenate([gi[x] for x in r.choice(us,len(us))])]) for _ in range(n)])
D1=run(G1,G2)
best=None;bv=-1
for grp,m in (("first3",D1.k<3),("4+",D1.k>=3)):
    for X in ("L","MC","TOP"):
        d=D1[m&(D1.X==X)]; v=d.hit.mean(); print("R1",grp,X,f"{100*v:.2f}% +-{100*boot(d,lambda z:z.hit.mean(),100):.2f} n{len(d)}")
        if grp=="first3" and v>bv: bv,best=v,X
print("best",best)
if best!="L":
    D2=run(G2,10**12); D2=D2[(D2.k<3)&D2.clk]
    a=D2[D2.X=="L"]; b=D2[D2.X==best]
    # per-event comparison: policy pick on slate -> best else (not scored); compute rates per user
    def stats(d): return d.groupby("u").hit.agg(["sum","size"])
    A,B=stats(a),stats(b); uu=sorted(set(A.index)|set(B.index))
    za=A.reindex(uu).fillna(0).to_numpy(); zb=B.reindex(uu).fillna(0).to_numpy()
    r=lambda z:z[:,0].sum()/z[:,1].sum()
    d=r(zb)-r(za); rg=np.random.default_rng(1)
    ds=np.std([r(zb[q])-r(za[q]) for q in rg.integers(0,len(uu),(200,len(uu)))])
    h=np.array([int(hashlib.md5(x.encode()).hexdigest(),16)%2 for x in uu])
    hv=[r(zb[h==q])-r(za[h==q]) for q in (0,1)]
    # differing events: events where both on slate and picks differ
    m=a.merge(b,on=["u"],how="inner")
    print(f"L {100*r(za):.2f}% (n{int(za[:,1].sum())}) {best} {100*r(zb):.2f}% (n{int(zb[:,1].sum())}) diff {100*d:+.2f}+-{100*ds:.2f} z{d/ds:.1f} halves {100*hv[0]:+.2f}/{100*hv[1]:+.2f}  scored events {best} {len(b)}")
