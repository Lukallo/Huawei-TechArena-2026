import pandas as pd, numpy as np, hashlib, sys
D="C:/Users/luka/Documents/Huawei/"
def run(r, cur=None):
    inp=f"{D}phase-2-round-{r}-input/"
    fb=pd.read_parquet(inp+"feedback_long.parquet"); cat=pd.read_parquet(inp+"catalog.parquet").set_index("itemID"); x=pd.read_parquet(inp+"x_pred.parquet"); lab=pd.read_parquet(f"lab{r}.parquet")
    t0=x.timestamp.min()
    us=fb.groupby("user_id").clicked.sum(); zu=set(us[us==0].index)
    xz=x[x.user_id.isin(zu)].copy(); last=xz.groupby("user_id").timestamp.transform("max")
    pop=fb[(fb.timestamp>=t0-5*86400)&(fb.clicked==1)].itemID.value_counts()
    top=list(pop.index[:60]); vf=cat.valid_from.reindex(top).to_numpy(); vt=cat.valid_to.reindex(top).to_numpy()
    seen=fb[fb.user_id.isin(zu)].groupby("user_id").itemID.agg(set).to_dict()
    print(f"round {r}: zero-click users {len(zu)}, rows {len(xz)}; seen-share of top10:",[round(np.mean([top[i] in seen[u] for u in zu]),2) for i in range(10)])
    def pick(u,t,tl,mode):
        for i,it in enumerate(top):
            if not (vf[i]<=t<vt[i]): continue
            if mode in("B","C") and it in seen[u]: continue
            if mode in("C","V") and vt[i]<=tl: continue
            return it
        return top[0]
    ck=lab[lab.clicked==1][["rowid","itemID"]].rename(columns={"itemID":"ci"})
    xz=xz.merge(ck,on="rowid"); xz["tl"]=xz.groupby("user_id").timestamp.transform("max")
    lz=lab[lab.rowid.isin(xz.rowid)]
    res={}
    for mode in ("N","B","C","V"):
        xz[mode]=[pick(u,t,tl,mode) for u,t,tl in zip(xz.user_id,xz.timestamp,xz.tl)]
    if cur is not None: xz=xz.merge(cur,on="rowid",how="left"); modes=["cur","N","B","C","V"]
    else: modes=["N","B","C","V"]
    tot=lab[lab.clicked==1].rowid.nunique()
    xz["half"]=xz.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2); xz["late"]=(xz.timestamp-t0)>=2*86400
    base=modes[0]
    for mo in modes:
        h=(xz[mo]==xz.ci).to_numpy(float); ons=lz.merge(xz[["rowid",mo]],on="rowid"); ons=(ons.itemID==ons[mo]).groupby(ons.rowid).max().mean()
        d=h-(xz[base]==xz.ci).to_numpy(float)
        g=pd.Series(d).groupby(xz.user_id.to_numpy()).sum().to_numpy(); rng=np.random.default_rng(0); se=(g[rng.integers(0,len(g),(1000,len(g)))].sum(1)/tot*100).std()
        print(f"  {mo:4s} seg hit {h.mean()*100:6.2f} (n={len(h)}) on-slate {ons*100:5.1f}%  total diff vs {base} {d.sum()/tot*100:+.3f} (SE {se:.3f}) halves {d[xz.half==0].sum()/tot*100:+.3f}/{d[xz.half==1].sum()/tot*100:+.3f} days01/24 {d[~xz.late].sum()/tot*100:+.3f}/{d[xz.late].sum()/tot*100:+.3f}  distinct picks {xz[mo].nunique()}")
run(1)
cur=pd.read_csv("C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r3test2/p_miss.csv").rename(columns={"itemID":"cur"})
run(2,cur)
