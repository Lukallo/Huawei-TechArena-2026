import pandas as pd, numpy as np
B="C:/Users/luka/Documents/Huawei/"
WIN={1:(1736380800,1736812800),2:(1736812800,1737244800)}
OFF={1:B+"wt_data2/venue_data/round-1/r1_ours_submitted_model_r1sf.csv",2:B+"wt_data2/venue_data/round-2/r2_ours_submitted_model_r2ad.csv"}
OFFICIAL={1:27.17,2:48.53}
def load(r):
    lab=pd.read_csv(B+f"phase-2-round-{r}-labels.csv")
    lo,hi=WIN[r]
    lab=lab[(lab.timestamp>=lo)&(lab.timestamp<hi)]
    xp=pd.read_csv(B+f"phase-2-round-{r}-input/x_pred.csv")
    off=pd.read_csv(OFF[r]).rename(columns={"itemID":"ours"})
    xp=xp.merge(off,on="rowid",how="left")
    cat=pd.read_csv(B+f"phase-2-round-{r}-input/catalog.csv")
    fb=pd.read_parquet(B+f"phase-2-round-{r}-input/feedback_long.parquet")
    ev=lab.groupby("event_id").agg(user_id=("user_id","first"),timestamp=("timestamp","first"),n=("itemID","size"),nclk=("clicked","sum")).reset_index()
    clk=lab[lab.clicked==1][["event_id","itemID"]].rename(columns={"itemID":"clicked_item"})
    ev=ev.merge(clk,on="event_id",how="left")
    ev=ev.merge(xp,on=["user_id","timestamp"],how="outer",indicator=True)
    return lab,xp,cat,fb,ev
