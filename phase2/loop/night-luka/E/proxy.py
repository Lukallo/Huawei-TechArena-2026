# per-user consistency proxy: item X offered by us at row r is "ours-only" if X is absent from every other row of the same user
# where we did NOT offer X and X was valid (rivals submit once per round; their offer can depend only on the row timestamp)
import pandas as pd, numpy as np
def other_rows(ev,lab,cat,col):
    """ev: rowid,event_id,user_id,timestamp,<col>; returns per row: n_cf (counterfactual rows of the user where X valid, not offered by us), n_cf_on (X on slate there)"""
    sl=set(zip(lab.event_id,lab.itemID))
    ui=ev[["user_id",col]].drop_duplicates().rename(columns={col:"X"})
    rows=ev[["user_id","event_id","timestamp","r2ad" if "r2ad" in ev else "ours"]].rename(columns={"r2ad":"ours"}) if False else ev[["user_id","event_id","timestamp","OURS"]]
    m=ui.merge(rows,on="user_id"); m=m[m.OURS!=m.X]
    vf=m.X.map(cat.valid_from); vt=m.X.map(cat.valid_to); m=m[(vf<=m.timestamp)&(m.timestamp<vt)]
    m["on"]=[(e,i) in sl for e,i in zip(m.event_id,m.X)]
    a=m.groupby(["user_id","X"]).agg(n_cf=("on","size"),n_cf_on=("on","sum")).reset_index()
    return a
