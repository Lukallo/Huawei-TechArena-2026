import pandas as pd, numpy as np, lightgbm as lgb, hashlib
from feat import F
B="C:/Users/luka/Documents/Huawei/"
picks={1:B+"wt_data2/venue_data/round-1/r1_ours_submitted_model_r1sf.csv",2:B+"wt_data2/venue_data/round-2/r2_ours_submitted_model_r2ad.csv"}
tgt={1:27.17,2:48.53}
for r in (1,2):
    d=pd.read_pickle(f"d{r}.pkl")
    h=d.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%5).to_numpy()
    d["s"]=0.0
    for f in range(5):
        tr=d[(h!=f)&(d.c==1)]
        m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,min_child_samples=100,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1,n_jobs=4)
        m.fit(tr[F],tr.clicked)
        d.loc[h==f,"s"]=m.predict_proba(d.loc[h==f,F])[:,1]
    d["pn"]=d.s/d.groupby("rowid").s.transform("sum")
    # also a click model P(any click) per row for alt weighting
    d.to_pickle(f"dp{r}.pkl")
    p=pd.read_csv(picks[r]).rename(columns={"itemID":"ours"})
    o=d.merge(p,on="rowid"); o=o[o.itemID==o.ours]
    ev=d.drop_duplicates("rowid")[["rowid","user_id","c","k","day"]].merge(o[["rowid","pn","s","clicked"]],on="rowid",how="left").fillna({"pn":0,"s":0,"clicked":0})
    cl=ev.c==1
    ll=-np.log(d[(d.c==1)&(d.clicked==1)].pn.clip(1e-9)).mean()
    print(f"round {r}: slate-norm logloss {ll:.4f}; clicked rows: realised {ev.clicked[cl].mean()*100:.2f} model {ev.pn[cl].mean()*100:.2f}; ALL rows model {ev.pn.mean()*100:.2f} (target {tgt[r]}); noclick rows model {ev.pn[~cl].mean()*100:.2f}")
    # user-bootstrap SE of all-rows mean
    g=ev.groupby("user_id").pn.sum().to_numpy(); idx=np.random.default_rng(0).integers(0,len(g),(400,len(g)))
    print("   SE(all-rows mean, user boot) %.2f"%((g[idx].sum(1)/len(ev)*100).std()))
    # hybrid: clicked rows realised + noclick rows model
    print("   hybrid realised-on-clicked + model-on-noclick: %.2f"%(((ev.clicked[cl].sum()+ev.pn[~cl].sum())/len(ev))*100))
    print("   unnormalised-argmax share all rows %.2f"%( (o.set_index('rowid').s.reindex(ev.rowid).fillna(0).to_numpy()>=d.groupby('rowid').s.max().reindex(ev.rowid).to_numpy()-1e-12).mean()*100))
    print("   by k: model all / model clicked / realised", ev.groupby("k").pn.mean().round(3).head(6).to_dict(), ev[cl].groupby("k").pn.mean().round(3).head(6).to_dict(), ev[cl].groupby("k").clicked.mean().round(3).head(6).to_dict())
