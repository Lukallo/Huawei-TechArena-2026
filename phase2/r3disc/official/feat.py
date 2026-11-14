# build per-(event,item) features for round-window slates, history strictly before the event
from load import *
import sys
def build(r):
    lab=pd.read_csv(B+f"phase-2-round-{r}-labels.csv")
    lo,hi=WIN[r]
    lab=lab.sort_values(["timestamp","event_id"],kind="stable").reset_index(drop=True)
    g=lab.groupby(["user_id","itemID"])
    lab["pshow"]=g.cumcount()
    lab["pclk"]=g.clicked.cumsum()-lab.clicked
    # last click time on item by user before
    lab["tclk"]=np.where(lab.clicked==1,lab.timestamp,np.nan)
    lab["lastclk"]=g.tclk.transform(lambda s:s.shift().ffill())
    lab["rec_d"]=((lab.timestamp-lab.lastclk)/86400).fillna(99)
    # user totals before event
    evu=lab.drop_duplicates("event_id")[["event_id","user_id","timestamp"]].copy()
    evc=lab.groupby("event_id",sort=False).clicked.sum()
    evu["c"]=evu.event_id.map(evc)
    evu["u_ev"]=evu.groupby("user_id").cumcount()
    evu["u_clk"]=evu.groupby("user_id").c.cumsum()-evu.c
    lab=lab.merge(evu[["event_id","u_ev","u_clk"]],on="event_id")
    pre=lab[lab.timestamp<lo]
    pop=pre.groupby("itemID").clicked.agg(["sum","size"])
    lab["i_clk"]=lab.itemID.map(pop["sum"]).fillna(0); lab["i_show"]=lab.itemID.map(pop["size"]).fillna(0)
    w=lab[(lab.timestamp>=lo)&(lab.timestamp<hi)].copy()
    w["n"]=w.groupby("event_id").itemID.transform("size")
    w["evclk"]=w.groupby("event_id").clicked.transform("sum")
    # rank of pclk within user's history: is this the user's max-clicked item among slate
    w["pclk_share"]=w.pclk/np.maximum(w.u_clk,1)
    xp=pd.read_csv(B+f"phase-2-round-{r}-input/x_pred.csv").drop_duplicates(["user_id","timestamp"])
    off=pd.read_csv(OFF[r]).rename(columns={"itemID":"ours"})
    xp=xp.merge(off,on="rowid")
    w=w.merge(xp,on=["user_id","timestamp"],how="left")
    w["is_ours"]=(w.itemID==w.ours).astype(int)
    w["day"]=(w.timestamp-lo)//86400
    w.drop(columns=["tclk","lastclk"]).to_pickle(f"w{r}.pkl")
    print(r,len(w),w.event_id.nunique(),w.is_ours.groupby(w.event_id).sum().value_counts().to_dict())
for r in (1,2): build(r)
