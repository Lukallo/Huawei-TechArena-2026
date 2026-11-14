import pandas as pd, numpy as np, pickle, lightgbm as lgb, hashlib, sys
B="C:/Users/luka/Documents/Huawei/"
def build(r):
    lab=pd.read_csv(B+f"phase-2-round-{r}-labels.csv",dtype={"timestamp":np.int64}).drop_duplicates(["event_id","itemID"])
    x=pd.read_csv(B+f"phase-2-round-{r}-input/x_pred.csv",dtype={"timestamp":np.int64})
    cat=pd.read_csv(B+f"phase-2-round-{r}-input/catalog.csv")
    lab=lab.sort_values(["timestamp","event_id"],kind="stable").reset_index(drop=True)
    g=lab.groupby(["user_id","itemID"])
    lab["ui_imp"]=g.cumcount(); lab["ui_clk"]=g.clicked.cumsum()-lab.clicked
    lab["ui_last"]=lab.timestamp-g.timestamp.shift(1)
    lab["ck_ts"]=lab.timestamp.where(lab.clicked==1)
    lab["ui_lastclk"]=lab.timestamp-g.ck_ts.transform(lambda s:s.shift(1).ffill())
    # run of consecutive unclicked impressions since last click
    gi=lab.groupby("itemID")
    lab["i_imp"]=gi.cumcount(); lab["i_clk"]=gi.clicked.cumsum()-lab.clicked
    e=lab.drop_duplicates("event_id")[["event_id","user_id","timestamp"]].copy()
    ec=lab.groupby("event_id",sort=False).clicked.max(); e["c"]=ec.reindex(e.event_id).to_numpy()
    gu=e.groupby("user_id"); e["u_ev"]=gu.cumcount(); e["u_clk"]=gu.c.cumsum()-e.c
    e["u_gap"]=e.timestamp-gu.timestamp.shift(1)
    lab=lab.merge(e[["event_id","c","u_ev","u_clk","u_gap"]],on="event_id")
    # number of distinct items user clicked before
    lab["k"]=lab.groupby("event_id").itemID.transform("size")
    lab=lab.merge(cat,on="itemID",how="left")
    lab["age"]=lab.timestamp-lab.valid_from; lab["ttl"]=lab.valid_to-lab.timestamp
    lab["i_ctr"]=lab.i_clk/(lab.i_imp+5)
    lab["ui_ctr"]=lab.ui_clk/(lab.ui_imp+1)
    lab["u_ctr"]=lab.u_clk/(lab.u_ev+2)
    for c in ["ui_imp","ui_clk","ui_ctr","i_ctr","i_imp"]:
        ge=lab.groupby("event_id")[c]
        s=ge.transform("sum"); m=ge.transform("max")
        lab["o_sum_"+c]=s-lab[c]; lab["max_"+c]=m; lab["rk_"+c]=ge.rank(ascending=False,method="average")
    d=lab.merge(x,on=["user_id","timestamp"])
    d["day"]=(d.timestamp-x.timestamp.min())//86400
    return d
F=["ui_imp","ui_clk","ui_last","ui_lastclk","i_imp","i_clk","u_ev","u_clk","u_gap","k","age","ttl","i_ctr","ui_ctr","u_ctr","day"]+[p+c for c in ["ui_imp","ui_clk","ui_ctr","i_ctr","i_imp"] for p in ["o_sum_","max_","rk_"]]
if __name__=="__main__":
    for r in (1,2):
        d=build(r); d.to_pickle(f"d{r}.pkl"); print(r,d.shape)
