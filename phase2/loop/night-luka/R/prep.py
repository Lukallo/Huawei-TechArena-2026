import pandas as pd, numpy as np, hashlib
B="C:/Users/luka/Documents/Huawei/"; I=B+"phase-2-round-2-input/"
S="C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/"
cat=pd.read_csv(I+"catalog.csv").set_index("itemID")
fb=pd.read_csv(I+"feedback_long.csv"); x=pd.read_csv(I+"x_pred.csv"); lab=pd.read_csv(B+"phase-2-round-2-labels.csv")
T0=x.timestamp.min(); print("T0",T0,"x span h",(x.timestamp.max()-T0)/3600,"fb span d",(fb.timestamp.min()-T0)/86400,(fb.timestamp.max()-T0)/86400)
x=x.sort_values(["user_id","timestamp"]); x["k"]=x.groupby("user_id").cumcount(); x["hr"]=(x.timestamp-T0)/3600
x["gap"]=x.groupby("user_id").timestamp.diff()/3600; x["first_hr"]=x.groupby("user_id").hr.transform("min")
print("rows/user",x.groupby("user_id").size().describe()[["min","max"]].tolist())
print("gap h quantiles",x.gap.quantile([.01,.1,.25,.5,.75,.9,.99]).round(2).tolist())
print("first_hr quantiles",x.drop_duplicates("user_id").first_hr.quantile([.1,.5,.9,.99]).round(1).tolist())
print("hr of k quantiles (median) ",x.groupby("k").hr.median().round(0).tolist())
print("rows per user per day", x.assign(d=(x.hr//24)).groupby(["user_id","d"]).size().value_counts().head(8).to_dict())
print("ts mod 3600 nunique",(x.timestamp%3600).nunique(),"mod 60",(x.timestamp%60).nunique())
# labels
ev=lab.groupby("event_id").agg(user_id=("user_id","first"),timestamp=("timestamp","first"),clicked=("clicked","max"),n=("itemID","size")).reset_index()
ck=lab[lab.clicked==1][["event_id","itemID"]].rename(columns={"itemID":"ci"})
ev=ev.merge(ck,on="event_id",how="left").merge(x,on=["user_id","timestamp"])
seen=set(fb.user_id); ev["known"]=ev.user_id.isin(seen)
ev["r3"]=ev.rowid.map(pd.read_csv(S+"r3test2/p_miss.csv").set_index("rowid").itemID)
ev["half"]=ev.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
ev.to_pickle("rows.pkl"); lab.to_pickle("lab.pkl")
# history state
fe=fb.groupby("event_id").agg(user_id=("user_id","first"),ts=("timestamp","first"),eclk=("clicked","max")).reset_index()
fe["j"]=fe.sort_values(["user_id","ts","event_id"]).groupby("user_id").cumcount(); fe["J"]=fe.groupby("user_id").j.transform("max")
fbj=fb.merge(fe[["event_id","j","J","eclk","ts"]],on="event_id"); fbj.to_pickle("fbj.pkl")
print("fb events",len(fe),"click rate",fe.eclk.mean(),"events/user q",fe.groupby("user_id").size().quantile([.1,.5,.9]).tolist())
print("fb event days rel T0 hist",np.histogram((fe.ts-T0)/86400,bins=[-400,-30,-10,-8,-7,-6,-5,-4,-3,-2,-1,0,5])[0].tolist())
print("slate size in fb by period: pre -5d",fbj[fbj.ts<T0-5*86400].groupby("event_id").size().mean(),"last5d",fbj[fbj.ts>=T0-5*86400].groupby("event_id").size().mean())
