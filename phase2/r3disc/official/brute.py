import pandas as pd, numpy as np
T={1:27.17,2:48.53}; out={}
for r in (1,2):
    ev=pd.read_pickle(f"ev{r}.pkl").drop_duplicates("event_id"); ev["hour"]=ev.timestamp//3600
    c=ev[ev.clk]; R={}
    R["wins/clicks (realised)"]=c.win.mean()
    R["wins/rows"]=ev.win.mean()
    u=ev.groupby("user_id").agg(w=("win","sum"),c=("clk","sum"))
    R["per-user mean (clickers)"]=(u.w/u.c).mean()
    R["per-user mean (non-clickers=0)"]=(u.w/u.c).fillna(0).mean()
    R["users>=1 win / users>=1 click"]=(u.w>0).sum()/(u.c>0).sum()
    ud=ev.groupby(["user_id","day"]).agg(w=("win","sum"),c=("clk","sum"))
    R["per-(user,day) mean"]=(ud.w/ud.c).mean()
    R["(user,day)>=1 win / >=1 click"]=(ud.w>0).sum()/(ud.c>0).sum()
    R["per-day mean"]=c.groupby("day").win.mean().mean()
    R["per-hour mean"]=c.groupby("hour").win.mean().mean()
    R["per-n mean (unweighted over n)"]=c.groupby("n").win.mean().mean()
    R["per-our-item mean"]=c.groupby("ours").win.mean().mean()
    R["per-clicked-item mean"]=c.groupby("clicked_item").win.mean().mean()
    for nm,wt in (("n",c.n),("n-1",c.n-1),("1/n",1/c.n),("log n",np.log(c.n))):
        R[f"click-weighted by {nm}"]=(c.win*wt).sum()/wt.sum()
    R["excl new users"]=c[~c.new].win.mean()
    R["excl n==1 slates"]=c[c.n>1].win.mean()
    R["lift over 1/n: mean(win)-mean(1/n)+?"]=c.win.mean()-(1/c.n).mean()
    R["win/(1/n) ratio-of-sums /?"]=c.win.sum()/(1/c.n).sum()/5
    wr=c.groupby("n").win.mean(); R["ALL rows: winrate(n) stratified"]=ev.n.map(wr).mean()
    k=c.groupby(["n","new","day"]).win.mean(); R["ALL rows: n x new x day stratified"]=np.nanmean(pd.MultiIndex.from_frame(ev[["n","new","day"]]).map(k.to_dict()))
    p=pd.read_pickle(f"p{r}.pkl").p; R["ALL rows: GBM E[P(ours|click)] (user x-fit)"]=p.sum()/len(ev)
    q=pd.read_pickle(f"q{r}.pkl"); R["ALL rows: MNL+outside"]=q.q.mean(); R["ALL rows: IPW Hajek (MNL click prob)"]=(q.win/q.pc).sum()/(q.c/q.pc).sum()
    R["first click of each user only"]=c.sort_values("timestamp").drop_duplicates("user_id").win.mean()
    R["last click of each user only"]=c.sort_values("timestamp").drop_duplicates("user_id",keep="last").win.mean()
    out[r]=R
d=pd.DataFrame(out)*100; d.columns=["R1","R2"]; d["dR1"]=d.R1-27.17; d["dR2"]=d.R2-48.53; d["maxabs"]=d[["dR1","dR2"]].abs().max(axis=1)
pd.set_option("display.width",200); print(d.sort_values("maxabs").round(2).to_string())
d.round(3).to_csv("candidates.csv")
