# Expected conditional share: fit P(ours wins | slate clicked) on clicked rows (user-cross-fitted), average over ALL rows
import pandas as pd, numpy as np, sys, hashlib
import lightgbm as lgb
T={1:27.17,2:48.53}
def evfeat(w):
    w=w.copy()
    w["ctr"]=(w.i_clk+1)/(w.i_show+5)
    w["l"]=np.log1p(w.pclk); w["has"]=(w.pclk>0).astype(int); w["nev"]=(w.pshow==0).astype(int)
    o=w[w.is_ours==1].set_index("event_id")
    g=w[w.is_ours==0].groupby("event_id")
    e=pd.DataFrame({"n":o.n,"pclk":o.pclk,"pshow":o.pshow,"rec":o.rec_d,"u_clk":o.u_clk,"u_ev":o.u_ev,"ctr":o.ctr,"share":o.pclk_share,
       "day":o.day,"user":o.user_id,"y":o.clicked,"evclk":o.evclk})
    e["o_max"]=g.pclk.max(); e["o_sum"]=g.pclk.sum(); e["o_n1"]=g.has.sum(); e["o_ctr"]=g.ctr.sum(); e["o_minrec"]=g.rec_d.min()
    e["o_show"]=g.pshow.sum(); e["o_never"]=g.nev.sum()
    return e.fillna(0)
F=["n","pclk","pshow","rec","u_clk","u_ev","ctr","share","o_max","o_sum","o_n1","o_ctr","o_minrec","o_show","o_never"]
for r in (1,2):
    w=pd.read_pickle(f"w{r}.pkl"); e=evfeat(w); e.to_pickle(f"e{r}.pkl")
    fold=e.user.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%5).values
    p=np.zeros(len(e)); c=(e.evclk==1).values
    for k in range(5):
        tr=c&(fold!=k); m=lgb.train(dict(objective='binary',learning_rate=0.05,num_leaves=31,lambda_l2=1.0,min_data_in_leaf=40,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.8,verbose=-1),lgb.Dataset(e.loc[tr,F],e.loc[tr,'y']),300)
        p[fold==k]=m.predict(e.loc[fold==k,F])
    e["p"]=p; e[["p"]].to_pickle(f"p{r}.pkl")
    ll=-np.mean(np.where(e.y[c]==1,np.log(p[c]),np.log(1-p[c])))
    print(f"R{r} target {T[r]} | realised {100*e.y[c].mean():.2f} | E on clicked {100*p[c].mean():.2f} | E on ALL rows {100*p.mean():.2f} | E on no-click {100*p[~c].mean():.2f} | logloss {ll:.4f} | rows {len(e)}")
    u=e.assign(c=c).groupby("user")
    print("    per-user mean of E over all rows (same as all rows):",100*u.p.mean().mean(), "| hybrid realised-on-clicked + E-on-noclick:",100*(e.y[c].sum()+p[~c].sum())/len(e))
    # bootstrap SE over users for E on ALL
    us=u.p.sum().values; rng=np.random.default_rng(0)
    bs=[us[rng.integers(0,len(us),len(us))].sum()/len(e) for _ in range(300)]; print("    user-bootstrap SE of E(all):",100*np.std(bs))
