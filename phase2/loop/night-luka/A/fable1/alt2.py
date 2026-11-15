import pandas as pd, numpy as np, hashlib
B="C:/Users/luka/Documents/Huawei/"
PM="C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r3test2/p_miss.csv"
d=pd.read_pickle("dp2.pkl").drop_duplicates(["rowid","itemID"])
x=pd.read_csv(B+"phase-2-round-2-input/x_pred.csv",dtype={"timestamp":np.int64})
cat=pd.read_csv(B+"phase-2-round-2-input/catalog.csv")
fb=pd.read_parquet(B+"phase-2-round-2-input/feedback_long.parquet"); fb["timestamp"]=fb.timestamp.astype(np.int64)
T0=x.timestamp.min()
ev=pd.read_pickle("ev2seg.pkl")
ev["ts"]=x.set_index("rowid").timestamp.reindex(ev.index)
ev["ri"]=ev.groupby("user_id").ts.rank(method="first")
pn=d.set_index(["rowid","itemID"]).pn; ck=d.set_index(["rowid","itemID"]).clicked
base=pd.read_csv(PM).set_index("rowid").itemID.reindex(ev.index)
def sc(p):
    idx=pd.MultiIndex.from_arrays([ev.index,p.to_numpy()])
    return pn.reindex(idx).fillna(0).to_numpy(), ck.reindex(idx).fillna(0).to_numpy(), pn.reindex(idx).notna().to_numpy()
bp,bh,bon=sc(base); cl=(ev.c==1).to_numpy()
hf=ev.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2).to_numpy()
for s in ["new","k0"]:
    m=ev.seg==s
    print(s,"base distinct items",base[m].nunique(),"by row idx model:",ev[m].assign(bp=bp[m]).groupby(pd.cut(ev[m].ri,[0,1,3,6,10,15])).bp.mean().round(3).to_dict(),
          "realised:",ev[m&(ev.c==1)].groupby(pd.cut(ev[m&(ev.c==1)].ri,[0,1,3,6,10,15])).bh.mean().round(3).to_dict())
# item-level global stats from input
fe=fb.sort_values("timestamp")
first=fe.drop_duplicates("user_id").event_id
uprior=fe.groupby("user_id").clicked.cumsum()-fe.clicked
fe["prior0"]=(uprior==0).to_numpy()   # approx: no prior click (item-rows within event counted, fine)
def stats(df,nm):
    g=df.groupby("itemID").clicked.agg(["size","sum"]); g.columns=[nm+"_imp",nm+"_clk"]; return g
it=cat.set_index("itemID")
for nd in (1,2,5,99):
    it=it.join(stats(fe[fe.timestamp>=T0-nd*86400],f"d{nd}"))
it=it.join(stats(fe[fe.event_id.isin(first)],"first")).join(stats(fe[fe.prior0],"p0")).join(stats(fe[fe.prior0&(fe.timestamp>=T0-5*86400)],"p0d5")).fillna(0)
xs=x.sort_values("timestamp"); itv=it.reset_index()
vf=itv.valid_from.to_numpy(); vt=itv.valid_to.to_numpy(); ids=itv.itemID.to_numpy()
def pick(score,rows):
    out={}
    for rid,t in zip(rows.rowid,rows.timestamp):
        v=(vf<=t)&(t<vt); sc_=np.where(v,score,-1); out[rid]=ids[sc_.argmax()]
    return pd.Series(out)
rows=x[x.rowid.isin(ev.index[ev.seg.isin(["new","k0"])])]
cands={}
for nm in ["d1","d2","d5","d99","first","p0","p0d5"]:
    cands[nm+"_clk"]=itv[nm+"_clk"].to_numpy()
    for a in (20,100): cands[f"{nm}_ctr{a}"]=(itv[nm+"_clk"]/(itv[nm+"_imp"]+a)).to_numpy()
def rep(name,p,mask):
    q=base.copy(); pr=p.reindex(ev.index); m=mask&pr.notna().to_numpy(); q[m]=pr[m]
    ap,ah,aon=sc(q); dm=(ap-bp); dr=(ah-bh); ch=(q!=base).to_numpy()
    def se(v,den):
        g=pd.Series(v).groupby(ev.user_id.to_numpy()).sum().to_numpy(); i=np.random.default_rng(0).integers(0,len(g),(300,len(g))); return (g[i].sum(1)/den*100).std()
    print(f"{name:18s} chg {ch.mean()*100:5.1f}% on(chg) {aon[ch].mean()*100 if ch.any() else 0:5.1f} d_model {dm.mean()*100:+.2f} (SE {se(dm,len(ev)):.2f}) halves {dm[hf==0].mean()*100:+.2f}/{dm[hf==1].mean()*100:+.2f} d01 {dm[(ev.day<=1).to_numpy()].mean()*100:+.2f} d24 {dm[(ev.day>=2).to_numpy()].mean()*100:+.2f} | d_real {dr[cl].mean()*100:+.2f} (SE {se(dr*cl,cl.sum()):.2f})")
P={}
for nm,s in cands.items():
    P[nm]=pick(s,rows)
    for sg in ["new","k0"]: rep(nm+"@"+sg,P[nm],(ev.seg==sg).to_numpy())
pd.to_pickle(P,"P.pkl"); it.to_pickle("it.pkl")
