import pandas as pd, numpy as np, collections, lightgbm as lgb
ev = pd.read_pickle("ev2.pkl"); fb = pd.read_parquet("r2in/feedback_long.parquet")
R1=1736380800; R0=1736812800
fe = fb.groupby("event_id").agg(user_id=("user_id","first"), t=("timestamp","first"), c=("clicked","max")).reset_index()
fe["r1"]=fe.t>=R1
ua = fe.groupby("user_id").agg(h_n=("c","size"), h_cr=("c","mean"))
ur = fe[fe.r1].groupby("user_id").agg(r1_n=("c","size"), r1_cr=("c","mean"))
up = fe[~fe.r1].groupby("user_id").agg(pre_n=("c","size"), pre_cr=("c","mean"))
ev = ev.join(ua, on="user_id").join(ur, on="user_id").join(up, on="user_id")
cl = fb[fb.clicked==1].groupby(["user_id","itemID"]).size().to_dict(); sh = fb.groupby(["user_id","itemID"]).size().to_dict()
F=[]
for r in ev.itertuples():
    cs=[cl.get((r.user_id,i),0) for i in r.slate]; ss=[sh.get((r.user_id,i),0) for i in r.slate]
    F.append((max(cs), sum(cs), sum(1 for c in cs if c>0), sum(1 for s in ss if s==0), sum(ss), max((c/(s) if s else 0) for c,s in zip(cs,ss))))
ev[["s_maxc","s_sumc","s_npc","s_unseen","s_sums","s_maxr"]]=F
ev["day"]=(ev.timestamp-R0)/86400; ev["segc"]=ev.seg.map({"new":0,"novalid":1,"warm":2})
ev["npc"]=ev.npc.astype(int); ev["n"]=ev.n.astype(int)
feats=["n","k","day","segc","h_n","h_cr","r1_n","r1_cr","pre_n","pre_cr","s_maxc","s_sumc","s_npc","s_unseen","s_sums","s_maxr","npc"]
ev["phat"]=np.nan
for h in (0,1):
    tr=ev[ev.half!=h]; te=ev.half==h
    m=lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    m.fit(tr[feats], tr.clicked); ev.loc[te,"phat"]=m.predict_proba(ev.loc[te,feats])[:,1]
from sklearn.metrics import roc_auc_score
print("AUC", roc_auc_score(ev.clicked, ev.phat), "mean phat", ev.phat.mean(), "click", ev.clicked.mean())
ev["w"]=1/ev.phat.clip(0.03,1)
c=ev[ev.clicked==1]
print("sum w over clicked", c.w.sum(), "rows", len(ev))
print("by seg sum w / rows:", (c.groupby("seg").w.sum()/ev.groupby("seg").size()).round(3).to_dict())
print("by n sum w / rows:", (c.groupby("n").w.sum()/ev.groupby("n").size()).round(3).to_dict())
for nm in ("ad","p151"):
    h=(c[nm]==c.ci)
    print(nm, "realised", h.mean()*100, "IPW", (h*c.w).sum()/c.w.sum()*100)
ev.drop(columns=["slate"]).to_pickle("ev3.pkl"); ev[["rowid","phat","w"]].to_pickle("w.pkl")
print(pd.Series(m.feature_importances_, feats).sort_values().tail(8))
