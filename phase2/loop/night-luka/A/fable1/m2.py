import pandas as pd, numpy as np, glob, hashlib, pickle
B="C:/Users/luka/Documents/Huawei/"
out={}
for r in (1,2):
    lab=pd.read_csv(B+f"phase-2-round-{r}-labels.csv",dtype={"timestamp":np.int64})
    x=pd.read_csv(B+f"phase-2-round-{r}-input/x_pred.csv",dtype={"timestamp":np.int64})
    l=lab.merge(x,on=["user_id","timestamp"]).drop_duplicates(["rowid","itemID"])
    ev=l.groupby("rowid").agg(k=("itemID","size"),c=("clicked","max"),user_id=("user_id","first"),ts=("timestamp","first"))
    ck=l[l.clicked==1].drop_duplicates("rowid").set_index("rowid").itemID.reindex(ev.index)
    slates=l.groupby("rowid").itemID.apply(set)
    f=B+f"wt_data2/venue_data/round-{r}/"+("r1_ours_submitted_model_r1sf.csv" if r==1 else "r2_ours_submitted_model_r2ad.csv")
    p=pd.read_csv(f).set_index("rowid").itemID.reindex(ev.index)
    ev["p"]=p; ev["ci"]=ck
    ev["on"]=[p[i] in slates[i] for i in ev.index]
    ev["hit"]=(ev.p==ev.ci)
    ev["day"]=(ev.ts-ev.ts.min())//86400
    out[r]=(ev,l)
    c=ev[ev.c==1]
    print("round",r,"target",{1:27.17,2:48.53}[r])
    print(" micro %.2f"%(c.hit.mean()*100))
    u=c.groupby("user_id").hit.mean(); print(" macro-user (users with clicks) %.2f n=%d"%(u.mean()*100,len(u)))
    ua=ev.groupby("user_id").apply(lambda d: d.hit.sum()/max(d.c.sum(),1)); print(" macro-user all users (0 if none) %.2f"%(ua.mean()*100))
    print(" macro-day %.2f"%(c.groupby("day").hit.mean().mean()*100), c.groupby("day").hit.mean().round(3).to_dict())
    print(" by k hit|clicked", c.groupby("k").hit.mean().round(3).to_dict())
    print(" macro-k %.2f"%(c.groupby("k").hit.mean().mean()*100))
    print(" hit*k/sum(k)? %.2f"%((c.hit*c.k).sum()/c.k.sum()*100), " sum hit/k / sum 1/k %.2f"%((c.hit/c.k).sum()/(1/c.k).sum()*100))
    print(" mean 1/k all %.2f, clicked %.2f"%((1/ev.k).mean()*100,(1/c.k).mean()*100))
    print(" on-slate %.2f"%(ev.on.mean()*100))
    # item-level: share of items; macro over items clicked
    print(" macro-clicked-item %.2f"%(c.groupby("ci").hit.mean().mean()*100))
    # hits per users in x / clicks
    print(" hits/rows %.2f  hits/users %.3f"%(ev.hit.mean()*100, ev.hit.sum()/5000))
pickle.dump(out,open("ev.pkl","wb"))
