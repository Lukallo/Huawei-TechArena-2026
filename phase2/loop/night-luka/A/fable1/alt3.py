import pandas as pd, numpy as np, hashlib
B="C:/Users/luka/Documents/Huawei/"
PM="C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r3test2/p_miss.csv"
d=pd.read_pickle("dp2.pkl").drop_duplicates(["rowid","itemID"])
x=pd.read_csv(B+"phase-2-round-2-input/x_pred.csv",dtype={"timestamp":np.int64})
ev=pd.read_pickle("ev2seg.pkl"); ev["ts"]=x.set_index("rowid").timestamp.reindex(ev.index)
ev["ri"]=ev.groupby("user_id").ts.rank(method="first"); ev["rb"]=pd.cut(ev.ri,[0,1,3,6,10,15]).astype(str)
P=pd.read_pickle("P.pkl"); alts=pd.read_pickle("alts.pkl")
pn=d.set_index(["rowid","itemID"]).pn; ck=d.set_index(["rowid","itemID"]).clicked
base=pd.read_csv(PM).set_index("rowid").itemID.reindex(ev.index)
def sc(p):
    idx=pd.MultiIndex.from_arrays([ev.index,p.to_numpy()])
    return pn.reindex(idx).fillna(0).to_numpy(), ck.reindex(idx).fillna(0).to_numpy(), pn.reindex(idx).notna().to_numpy()
bp,bh,bon=sc(base); cl=(ev.c==1).to_numpy()
hf=ev.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2).to_numpy()
# diagnostics: slate composition for new / k0
d=d.join(ev[["seg","rb"]],on="rowid"); d["isbase"]=d.itemID.to_numpy()==base.reindex(d.rowid).to_numpy()
for s in ["new","k0"]:
    q=d[d.seg==s]
    top=q.groupby("itemID").agg(rows=("pn","size"),pn=("pn","mean"),isbase=("isbase","mean")).sort_values("rows",ascending=False).head(6)
    print(s,"top on-slate items (anon): rows share, mean pn, isbase"); print((top.assign(rows=top.rows/q.rowid.nunique()).round(3)).to_string(index=False))
    print("  distinct items on slates",q.itemID.nunique(),"distinct users' slates w/ user-specific items? items seen by <=3 users share of slate entries %.3f"%((q.groupby("itemID").user_id.transform("nunique")<=3).mean()))
def rep(name,p,mask):
    q=base.copy(); pr=p.reindex(ev.index); m=mask&pr.notna().to_numpy(); q[m]=pr[m]
    ap,ah,aon=sc(q); dm=(ap-bp); dr=(ah-bh); ch=(q!=base).to_numpy()
    def se(v,den):
        g=pd.Series(v).groupby(ev.user_id.to_numpy()).sum().to_numpy(); i=np.random.default_rng(0).integers(0,len(g),(300,len(g))); return (g[i].sum(1)/den*100).std()
    print(f"{name:26s} chg {ch.mean()*100:5.1f}% on(chg) {aon[ch].mean()*100 if ch.any() else 0:5.1f} d_model {dm.mean()*100:+.2f} (SE {se(dm,len(ev)):.2f}) halves {dm[hf==0].mean()*100:+.2f}/{dm[hf==1].mean()*100:+.2f} d01 {dm[(ev.day<=1).to_numpy()].mean()*100:+.2f} d24 {dm[(ev.day>=2).to_numpy()].mean()*100:+.2f} | d_real {dr[cl].mean()*100:+.2f} (SE {se(dr*cl,cl.sum()):.2f})")
for nm in ["p0d5_ctr20","d1_ctr100","d1_ctr20"]:
    for s in ["new","k0"]:
        for rb in sorted(ev.rb.unique()): rep(f"{nm}@{s}@ri{rb}",P[nm],((ev.seg==s)&(ev.rb==rb)).to_numpy())
for nm in ["C2_mostimp","C3_lastshown","C_mostimp5"]:
    rep(nm+"@k0",alts[nm],(ev.seg=="k0").to_numpy())
