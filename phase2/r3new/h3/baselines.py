import numpy as np, pandas as pd
D="C:/Users/luka/Documents/Huawei/phase-2-round-3-input/"; O="C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/h3/"
fb=pd.read_parquet(D+"feedback_long.parquet"); cat=pd.read_csv(D+"catalog.csv")
t0=fb.timestamp.min(); T2=t0+2*86400
tr=fb[fb.timestamp<T2]; te=fb[fb.timestamp>=T2]
ev=te.groupby("event_id").agg(user_id=("user_id","first"),timestamp=("timestamp","first")).reset_index()
ck=tr[tr.clicked==1].sort_values("timestamp")
last=ck.groupby("user_id").itemID.last(); first=ck.groupby("user_id").itemID.first()
g=tr.groupby("itemID").clicked.agg(["sum","size"]); pri=tr.clicked.mean(); g["ctr"]=(g["sum"]+50*pri)/(g["size"]+50)
popc=g["sum"].idxmax(); popr=g["ctr"].idxmax()
ck2=ck.assign(ctr=ck.itemID.map(g.ctr)); bestctr=ck2.sort_values(["ctr","timestamp"]).groupby("user_id").itemID.last()
def out(name,s):
    s.to_frame("itemID").assign(event_id=ev.event_id.values)[["event_id","itemID"]].to_csv(O+name,index=False)
fill=lambda s,d: s.fillna(d)
out("p_anchor.csv", fill(ev.user_id.map(last),popc))
out("p_firstclick.csv", fill(ev.user_id.map(first),popc))
out("p_bestctr_pastclick.csv", fill(ev.user_id.map(bestctr),popc))
out("p_pop_clicks.csv", pd.Series([popc]*len(ev)))
out("p_pop_ctr.csv", pd.Series([popr]*len(ev)))
out("p_anchor_popctr_cold.csv", fill(ev.user_id.map(last),popr))
print("day2 events",len(ev),"users with past clicks",ev.user_id.isin(last.index).mean().round(3), "popc",popc,"popr",popr)
