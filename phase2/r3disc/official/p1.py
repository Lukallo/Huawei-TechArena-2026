from load import *
for r in (1,2):
    lab,xp,cat,fb,ev=load(r)
    print("R",r,"events",lab.event_id.nunique(),"xp",len(xp),ev._merge.value_counts().to_dict())
    print(" dup (user,ts) in xp:",xp.duplicated(["user_id","timestamp"]).sum(),"ours missing",xp.ours.isna().sum())
    ev=ev[ev._merge=="both"].copy()
    on=lab.merge(ev[["event_id","ours"]],on="event_id"); on=on[on.itemID==on.ours]
    ev["onslate"]=ev.event_id.isin(on.event_id)
    ev["win"]=(ev.clicked_item==ev.ours)
    ev["clk"]=ev.clicked_item.notna()
    c=cat.set_index("itemID"); vf=ev.ours.map(c.valid_from); vt=ev.ours.map(c.valid_to)
    ev["valid"]=(vf<=ev.timestamp)&(ev.timestamp<vt)
    print(" onslate",ev.onslate.mean(),"valid",ev.valid.mean(),"clickrate",ev.clk.mean(),"slate n mean",ev.n.mean())
    print(" realised win/clicked",100*ev.win.sum()/ev.clk.sum()," win/all",100*ev.win.mean(), "target",OFFICIAL[r])
    ev["new"]=~ev.user_id.isin(fb.user_id.unique())
    ev["day"]=(ev.timestamp-WIN[r][0])//86400
    print(" per-user mean (users w/ click):",100*ev[ev.clk].groupby("user_id").win.mean().mean(), "per-user all-row rate:",100*ev.groupby("user_id").win.mean().mean())
    print(" per-day:",(100*ev[ev.clk].groupby("day").win.mean()).round(2).tolist(), "clicks/day",ev[ev.clk].groupby("day").size().tolist())
    print(" excl new:",100*ev[ev.clk&~ev.new].win.mean()," new only:",100*ev[ev.clk&ev.new].win.mean(),"new share",ev.new.mean())
    print(" by slate size:",(ev[ev.clk].groupby("n").win.agg(["mean","size"])).round(3).to_dict("index"))
    print(" click rate by n:",ev.groupby("n").clk.mean().round(3).to_dict())
    print(" mean 1/n on clicked:",100*(1/ev[ev.clk].n).mean(), " all",100*(1/ev.n).mean())
    ev.to_pickle(f"ev{r}.pkl")
