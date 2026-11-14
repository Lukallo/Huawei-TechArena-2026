# Item-level expected conditional share q_i for every item on every round slate (all 75k rows), + segments + mode-2 comparison
import pandas as pd, numpy as np, hashlib, lightgbm as lgb
from load import B, WIN
T={1:27.17,2:48.53}
for r in (1,2):
    full=pd.read_csv(B+"phase-2-round-2-labels.csv"); lo,hi=WIN[r]
    w=pd.read_pickle(f"w{r}.pkl")
    ui=full.groupby(["user_id","itemID"]).clicked.agg(["sum","size"]).rename(columns={"sum":"tc","size":"ts"}).reset_index()
    w=w.merge(ui,on=["user_id","itemID"],how="left")
    w["fc"]=w.tc-w.pclk-w.clicked; w["fs"]=w.ts-w.pshow-1; w["ac"]=w.pclk+w.fc; w["as_"]=w.pshow+w.fs; w["arate"]=(w.ac+0.5)/(w.as_+2)
    w["ctr"]=(w.i_clk+1)/(w.i_show+5)
    ut=full.drop_duplicates("event_id").groupby("user_id").size(); uc=full.groupby("user_id").clicked.sum()
    w["ut"]=w.user_id.map(ut); w["uc"]=w.user_id.map(uc)-w.evclk
    g=w.groupby("event_id")
    for col in ("ac","arate","as_","pclk","ctr"):
        s=g[col].transform("sum"); w[f"x_{col}_sum"]=s-w[col]
        w[f"x_{col}_max"]=g[col].transform("max"); w[f"x_{col}_rk"]=g[col].rank(ascending=False,method="average")
    F=["n","pclk","pshow","fc","fs","ac","as_","arate","rec_d","ctr","ut","uc","u_clk","u_ev"]+[c for c in w.columns if c.startswith("x_")]
    fold=w.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%5).values; c=(w.evclk==1).values
    s=np.zeros(len(w))
    for k in range(5):
        tr=c&(fold!=k)
        m=lgb.train(dict(objective='binary',learning_rate=0.04,num_leaves=31,lambda_l2=1.0,min_data_in_leaf=40,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.8,verbose=-1),lgb.Dataset(w.loc[tr,F],w.loc[tr,'clicked']),400)
        s[fold==k]=m.predict(w.loc[fold==k,F])
    w["q"]=s/pd.Series(s).groupby(w.event_id.values).transform("sum").values
    # user segment from the round INPUT feedback + catalogue validity
    fb=pd.read_parquet(B+f"phase-2-round-{r}-input/feedback_long.parquet"); cat=pd.read_csv(B+f"phase-2-round-{r}-input/catalog.csv").set_index("itemID")
    fc=fb[fb.clicked==1].groupby(["user_id","itemID"]).agg(k=("clicked","sum"),last=("timestamp","max")).reset_index()
    fc["vf"]=fc.itemID.map(cat.valid_from); fc["vt"]=fc.itemID.map(cat.valid_to)
    ev=w.drop_duplicates("event_id")[["event_id","user_id","timestamp","n","evclk","ours","day"]]
    cand=ev.merge(fc,on="user_id"); cand=cand[(cand.vf<=cand.timestamp)&(cand.timestamp<cand.vt)]
    m2=cand.sort_values(["event_id","k","last"],ascending=[True,False,False]).drop_duplicates("event_id").set_index("event_id").itemID
    ev["m2"]=ev.event_id.map(m2); known=set(fb.user_id.unique())
    ev["seg"]=np.where(~ev.user_id.isin(known),"new user",np.where(ev.m2.isna(),"known, no valid past click","has valid past click"))
    qi=w.set_index(["event_id","itemID"]).q; yi=w.set_index(["event_id","itemID"]).clicked
    ev["q_ours"]=pd.MultiIndex.from_frame(ev[["event_id","ours"]]).map(qi.to_dict()); ev["q_ours"]=ev.q_ours.fillna(0)
    ev["win"]=pd.MultiIndex.from_frame(ev[["event_id","ours"]]).map(yi.to_dict()); ev["win"]=ev.win.fillna(0)
    ev["m2f"]=ev.m2.fillna(ev.ours)
    ev["q_m2"]=pd.MultiIndex.from_frame(ev[["event_id","m2f"]]).map(qi.to_dict()); ev["m2_on"]=ev.q_m2.notna()
    ev["win_m2"]=pd.MultiIndex.from_frame(ev[["event_id","m2f"]]).map(yi.to_dict())
    ev.to_pickle(f"evq{r}.pkl"); w[["event_id","itemID","q","clicked","evclk"]].to_pickle(f"wq{r}.pkl")
    ck=ev.evclk==1
    print(f"\n=== R{r} target {T[r]}: item-model E[q_ours] ALL rows {100*ev.q_ours.mean():.2f} | clicked {100*ev.q_ours[ck].mean():.2f} vs realised {100*ev.win[ck].mean():.2f} | no-click {100*ev.q_ours[~ck].mean():.2f}")
    def tab(key):
        t=ev.groupby(key).apply(lambda d:pd.Series({"row_share":len(d)/len(ev),"click_share":(d.evclk==1).sum()/ck.sum(),"click_rate":(d.evclk==1).mean(),
            "realised_win|click":d.win[d.evclk==1].mean(),"E_q_allrows":d.q_ours.mean(),"contrib_realised":d.win[d.evclk==1].sum()/ck.sum(),"contrib_official":d.q_ours.sum()/len(ev)}))
        print((100*t).round(1).to_string())
    tab("seg"); ev["nb"]=ev.n.clip(upper=6); tab("nb")
    # ours vs mode 2 where mode-2 pick is on the realised slate and differs
    d=ev[ev.m2_on&(ev.m2f!=ev.ours)]; dc=d[d.evclk==1]
    print(f"mode2 on slate {100*ev.m2_on.mean():.1f}% of rows; differs from ours & on slate: {len(d)} rows ({len(dc)} clicked)")
    us=lambda x,by:x.groupby(by).sum().values
    def boot(num,den_n,users):
        a=num.groupby(users).sum().values; rng=np.random.default_rng(0); return np.std([a[rng.integers(0,len(a),len(a))].sum()/den_n for _ in range(300)])
    dr=(dc.win_m2-dc.win); de=(d.q_m2-d.q_ours)
    print(f"  mode2 - ours, REALISED scale (pts of score over all clicked slates): {100*dr.sum()/ck.sum():+.2f} (SE {100*boot(dr,ck.sum(),dc.user_id):.2f})")
    print(f"  mode2 - ours, OFFICIAL scale (expected q over all rows):              {100*de.sum()/len(ev):+.2f} (SE {100*boot(de,len(ev),d.user_id):.2f})  [of which clicked rows {100*de[d.evclk==1].sum()/len(ev):+.2f}, no-click rows {100*de[d.evclk!=1].sum()/len(ev):+.2f}]")
    print(f"  model check on clicked rows: E-diff {100*de[d.evclk==1].sum()/ck.sum():+.2f} vs realised {100*dr.sum()/ck.sum():+.2f}")
