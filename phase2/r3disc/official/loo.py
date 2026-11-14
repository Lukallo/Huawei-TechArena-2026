# Sharper estimate of E[P(ours|click,slate)] on ALL rows: user x item evidence from past AND future events (leave this event out)
import pandas as pd, numpy as np, hashlib, lightgbm as lgb
from load import B, WIN
T={1:27.17,2:48.53}
for r in (1,2):
    full=pd.read_csv(B+f"phase-2-round-2-labels.csv")   # round-2 labels file holds everything up to end of round 2
    w=pd.read_pickle(f"w{r}.pkl")
    ui=full.groupby(["user_id","itemID"]).clicked.agg(["sum","size"]).rename(columns={"sum":"tc","size":"ts"}).reset_index()
    w=w.merge(ui,on=["user_id","itemID"],how="left")
    w["fc"]=w.tc-w.pclk-w.clicked            # future clicks (after this event)
    w["fs"]=w.ts-w.pshow-1                   # future shows
    w["ac"]=w.pclk+w.fc; w["as_"]=w.pshow+w.fs; w["arate"]=(w.ac+0.5)/(w.as_+2)
    w["ctr"]=(w.i_clk+1)/(w.i_show+5)
    ut=full.drop_duplicates("event_id").groupby("user_id").size(); uc=full.groupby("user_id").clicked.sum()
    w["ut"]=w.user_id.map(ut); w["uc"]=w.user_id.map(uc)-w.evclk
    o=w[w.is_ours==1].set_index("event_id"); oth=w[w.is_ours==0].sort_values(["event_id","arate"],ascending=[True,False])
    g=oth.groupby("event_id")
    e=pd.DataFrame({"n":o.n,"pclk":o.pclk,"pshow":o.pshow,"fc":o.fc,"fs":o.fs,"ac":o.ac,"as_":o.as_,"arate":o.arate,"rec":o.rec_d,"ctr":o.ctr,
        "ut":o.ut,"uc":o.uc,"u_clk":o.u_clk,"u_ev":o.u_ev,"y":o.clicked,"evclk":o.evclk,"user":o.user_id})
    for nm,col in (("ac","ac"),("ar","arate"),("as","as_"),("pc","pclk"),("ctr","ctr")):
        e[f"o_{nm}_sum"]=g[col].sum(); e[f"o_{nm}_max"]=g[col].max()
    oth["rk"]=g.cumcount()
    for k in (0,1,2):
        t=oth[oth.rk==k].set_index("event_id"); e[f"o{k}_ac"]=t.ac; e[f"o{k}_as"]=t.as_; e[f"o{k}_ar"]=t.arate
    F=[c for c in e.columns if c not in ("y","evclk","user")]
    fold=e.user.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%5).values; c=(e.evclk==1).values
    for name,FF in (("past+future",F),("past only",[f for f in F if not any(s in f for s in ("fc","fs","ac","as","ar","ut","uc"))])):
        p=np.zeros(len(e))
        for k in range(5):
            tr=c&(fold!=k)
            m=lgb.train(dict(objective='binary',learning_rate=0.04,num_leaves=31,lambda_l2=1.0,min_data_in_leaf=40,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.8,verbose=-1),lgb.Dataset(e.loc[tr,FF],e.loc[tr,'y']),400)
            p[fold==k]=m.predict(e.loc[fold==k,FF])
        ll=-np.mean(np.where(e.y[c]==1,np.log(p[c]),np.log(1-p[c])))
        us=pd.Series(p).groupby(e.user.values).sum().values; rng=np.random.default_rng(0); N=75000
        se=100*np.std([us[rng.integers(0,len(us),len(us))].sum()/N for _ in range(300)])
        print(f"R{r} [{name}] target {T[r]} | realised {100*e.y[c].mean():.2f} | E clicked {100*p[c].mean():.2f} | E ALL rows {100*p.sum()/N:.2f} (SE {se:.2f}) | E no-click {100*p[~c].mean():.2f} | logloss(clicked) {ll:.4f}")
        if name=="past+future": e.assign(p=p)[["p","evclk","user","n","y"]].to_pickle(f"ploo{r}.pkl")
