import pandas as pd, numpy as np
for r,t in ((1,27.17),(2,48.53)):
    ev=pd.read_pickle(f"ev{r}.pkl").drop_duplicates("event_id")
    c=ev[ev.clk]
    wr=c.groupby("n").win.mean()
    print(r,"target",t,"realised",100*c.win.mean(),"| all-rows mean of winrate(n):",100*ev.n.map(wr).mean(),
      "| noclick rows only:",100*ev[~ev.clk].n.map(wr).mean())
    # by n x new
    k=c.groupby(["n","new"]).win.mean()
    v=pd.MultiIndex.from_frame(ev[["n","new"]]).map(k.to_dict())
    print("   n x new:",100*np.nanmean(v), " n x new x day:", end=" ")
    k=c.groupby(["n","new","day"]).win.mean(); v=pd.MultiIndex.from_frame(ev[["n","new","day"]]).map(k.to_dict()); print(100*np.nanmean(v))
    # per-user variants
    u=ev.groupby("user_id").agg(w=("win","sum"),c=("clk","sum"),rows=("win","size"))
    print("   users with>=1 click:",(u.c>0).mean(),"per-user mean:",100*(u.w/u.c).mean(), "rows/user",u.rows.describe()[["min","max"]].tolist())
    print("   (wins + noclick*?)/rows: wins/rows",100*ev.win.mean(), " (wins+noclk)/rows",100*(ev.win|~ev.clk).mean())
    # solve: target = (wins + a*noclick)/(clicks + a*noclick)
    W=ev.win.sum(); C=ev.clk.sum(); N=len(ev)-C
    a=(t/100*C-W)/(N*(1-t/100)); print("   implied a (no-click credit=1 wt a):",a)
    # target = (wins + b*noclick)/N_all
    print("   implied per-noclick credit b:",(t/100*len(ev)-W)/N, " ; credit if denominator all & noclick counted as 1/n:",100*(W+(1/ev[~ev.clk].n).sum())/len(ev))
