# Area A round 1: per-row INPUT-only features for click/no-click prediction + labels. Writes rows{r}.pkl
import pandas as pd, numpy as np, sys
B="C:/Users/luka/Documents/Huawei/"
WIN={1:(1736380800,1736812800),2:(1736812800,1737244800)}
OUT="C:/ta/night-luka/phase2/loop/night-luka/A/r1/"
def build(r):
    lo,hi=WIN[r]; I=B+f"phase-2-round-{r}-input/"
    xp=pd.read_csv(I+"x_pred.csv"); cat=pd.read_csv(I+"catalog.csv").set_index("itemID")
    fb=pd.read_parquet(I+"feedback_long.parquet")
    fb=fb[fb.timestamp<lo]
    e=fb.groupby("event_id").agg(user_id=("user_id","first"),ts=("timestamp","first"),clk=("clicked","max"),n=("itemID","size")).reset_index()
    e=e.sort_values(["user_id","ts"])
    u=e.groupby("user_id").agg(u_ev=("clk","size"),u_clk=("clk","sum"),u_last=("ts","max"),u_first=("ts","min"),u_n=("n","mean"))
    lc=e[e.clk==1].groupby("user_id").ts.max().rename("u_lastclk")
    u=u.join(lc)
    e2=e.merge(lc,on="user_id",how="left"); u["ev_since_clk"]=e2[(e2.u_lastclk.isna())|(e2.ts>e2.u_lastclk)].groupby("user_id").size()
    u["ev_since_clk"]=u.ev_since_clk.fillna(0)
    # recent click rate (last 10 events)
    e["rk"]=e.groupby("user_id").ts.rank(ascending=False,method="first")
    u["rate10"]=e[e.rk<=10].groupby("user_id").clk.mean()
    # per-day activity in history
    e["d"]=e.ts//86400; u["u_days"]=e.groupby("user_id").d.nunique()
    x=xp.merge(u,left_on="user_id",right_index=True,how="left")
    x["known"]=x.u_ev.notna().astype(int)
    x=x.sort_values(["user_id","timestamp"]).reset_index(drop=True)
    x["pos"]=x.groupby("user_id").cumcount()
    x["gap_prev"]=x.groupby("user_id").timestamp.diff()
    x.loc[x.pos==0,"gap_prev"]=(x.timestamp-x.u_last)[x.pos==0]
    x["gap_next"]=-x.groupby("user_id").timestamp.diff(-1)
    x["since_lastclk"]=x.timestamp-x.u_lastclk; x["since_last"]=x.timestamp-x.u_last
    x["hour"]=(x.timestamp%86400)/3600; x["day"]=(x.timestamp-lo)//86400
    x["rate"]=(x.u_clk.fillna(0)+1)/(x.u_ev.fillna(0)+2)
    x["rows_day"]=x.groupby(["user_id","day"]).timestamp.transform("size")
    x["span"]=x.groupby("user_id").timestamp.transform("max")-x.groupby("user_id").timestamp.transform("min")
    x["mingap"]=x[["gap_prev","gap_next"]].min(axis=1)
    # valid past clicks at row time
    pc=fb[fb.clicked==1].groupby(["user_id","itemID"]).size().rename("c").reset_index()
    pc["vf"]=pc.itemID.map(cat.valid_from); pc["vt"]=pc.itemID.map(cat.valid_to)
    m=x[["rowid","user_id","timestamp"]].merge(pc,on="user_id")
    m=m[(m.vf<=m.timestamp)&(m.timestamp<m.vt)]
    g=m.groupby("rowid").c.agg(["size","max","sum"]); x["nvalid"]=x.rowid.map(g["size"]).fillna(0); x["cmax"]=x.rowid.map(g["max"]).fillna(0)
    x["nitems_clk"]=x.user_id.map(pc.groupby("user_id").size()).fillna(0)
    # labels
    lab=pd.read_csv(B+f"phase-2-round-{r}-labels.csv"); lab=lab[(lab.timestamp>=lo)&(lab.timestamp<hi)]
    le=lab.groupby(["user_id","timestamp"]).agg(evclk=("clicked","max"),nslate=("itemID","size"),event_id=("event_id","first")).reset_index()
    x=x.merge(le,on=["user_id","timestamp"],how="left")
    x["r"]=r
    return x
F=["known","u_ev","u_clk","rate","rate10","ev_since_clk","since_lastclk","since_last","u_days","u_n","pos","gap_prev","gap_next","mingap","hour","day","rows_day","span","nvalid","cmax","nitems_clk"]
if __name__=="__main__":
    for r in (1,2):
        x=build(r); x.to_pickle(OUT+f"rows{r}.pkl")
        print(r,x.shape,"label missing",x.evclk.isna().sum(),"click rate",round(x.evclk.mean(),4),"known",round(x.known.mean(),3))
