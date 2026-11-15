import sys, numpy as np, pandas as pd
r=sys.argv[1]; H="C:/Users/luka/Documents/Huawei/"; I=H+f"phase-2-round-{r}-input/"
x=pd.read_csv(I+"x_pred.csv",dtype={"rowid":str}); lab=pd.read_csv(H+f"phase-2-round-{r}-labels.csv").merge(x,on=["user_id","timestamp"]).drop_duplicates(["rowid","itemID"])
fb=pd.read_csv(I+"feedback_long.csv"); pc=fb[fb.clicked==1].groupby("user_id").itemID.apply(set).to_dict()
ck=lab[lab.clicked==1].groupby("rowid").itemID.first(); sl=lab.groupby("rowid").itemID.apply(set)
X=x[x.rowid.isin(ck.index)].copy(); X["sas"]=X.rowid.map(pd.read_csv(f"sas_r{r}.csv",dtype={"rowid":str}).set_index("rowid").itemID)
X["anc"]=X.rowid.map(pd.read_csv(f"anchor_r{r}.csv",dtype={"rowid":str}).set_index("rowid").itemID)
X["known"]=X.user_id.isin(pc); X["past"]=[i in pc.get(u,()) for u,i in zip(X.user_id,X.sas)]
X["on"]=[i in sl[rr] for rr,i in zip(X.rowid,X.sas)]; X["win"]=X.sas==X.rowid.map(ck)
t=X[X.known&~X.past]; print(f"R{r} known users, SASRec non-past picks: clicked rows {len(t)} on-slate {t.on.mean():.3f} win|on {t.win[t.on].mean():.3f} (n_on {t.on.sum()}); sas==anchor among them {np.mean(t.sas==t.anc):.3f}")
# break-even: value of an off-slate non-past pick needed for SASRec to tie the anchor
aw=(X.anc==X.rowid.map(ck)).mean(); sw=X.win.mean(); ext=(X.known&~X.past&~X.on).mean()
print(f"   anchor realised {aw*100:.2f}, sas realised {sw*100:.2f}; off-slate non-past share {ext:.3f}; break-even value per such pick {(aw-sw)/ext:.3f}")
