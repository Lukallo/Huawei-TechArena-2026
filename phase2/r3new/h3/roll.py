# Rolling anchor-type baselines: every event on days 1-2 scored with history strictly before the event time.
import numpy as np, pandas as pd
D="C:/Users/luka/Documents/Huawei/phase-2-round-3-input/"; O="C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/h3/"
fb=pd.read_parquet(D+"feedback_long.parquet"); t0=fb.timestamp.min()
ev=fb.groupby("event_id").agg(user_id=("user_id","first"),timestamp=("timestamp","first")).reset_index()
ev=ev[ev.timestamp>=t0+86400].sort_values("timestamp")
ck=fb[fb.clicked==1][["user_id","timestamp","itemID"]].sort_values("timestamp")
# last click strictly before each event: merge_asof by user
e=pd.merge_asof(ev.sort_values("timestamp"),ck.rename(columns={"timestamp":"tc"}).sort_values("tc"),left_on="timestamp",right_on="tc",by="user_id",allow_exact_matches=False)
pre=fb[fb.timestamp<t0+86400]; popc=pre[pre.clicked==1].itemID.value_counts().idxmax()
e["itemID"]=e.itemID.fillna(popc)
e[["event_id","itemID"]].to_csv(O+"r_anchor.csv",index=False); print("events",len(e),"with past click",e.tc.notna().mean().round(3))
