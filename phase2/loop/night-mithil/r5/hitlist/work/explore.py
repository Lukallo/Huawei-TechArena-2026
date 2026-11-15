import pandas as pd, numpy as np, sys
inp=sys.argv[1]
fb=pd.read_csv(f"{inp}/feedback_long.csv"); x=pd.read_csv(f"{inp}/x_pred.csv"); cat=pd.read_csv(f"{inp}/catalog.csv").set_index("itemID")
t0=x.timestamp.min(); t1=x.timestamp.max()
print("events",fb.event_id.nunique(),"time",fb.timestamp.min(),fb.timestamp.max(),"xpred",t0,t1, "days before", (t0-fb.timestamp.min())/86400)
fb=fb.sort_values(["timestamp","event_id"])
fb["k"]=fb.groupby(["user_id","itemID"]).cumcount()+1   # exposure index of this item for this user
last=fb.timestamp.max(); ld=fb[fb.timestamp>=last-86400]; pd_=fb[(fb.timestamp<last-86400)&(fb.timestamp>=last-2*86400)]
g=fb.groupby("itemID").agg(shows=("clicked","size"),users=("user_id","nunique"),clicks=("clicked","sum"))
f1=fb[fb.k==1].groupby("itemID").agg(fe_shows=("clicked","size"),fe_win=("clicked","mean"))
g=g.join(f1).join(ld.groupby("itemID").size().rename("ld_shows")).join(pd_.groupby("itemID").size().rename("pd_shows"))
g=g.join(ld[ld.k==1].groupby("itemID").clicked.agg(["size","mean"]).rename(columns={"size":"ld_fe","mean":"ld_fe_win"}))
g["valid_round"]=[ (i in cat.index) and cat.at[i,"valid_from"]<=t0 and cat.at[i,"valid_to"]>t0 for i in g.index]
g["valid_end"]=[ (i in cat.index) and cat.at[i,"valid_to"]>=t1 for i in g.index]
g=g.fillna(0)
pd.set_option("display.width",250)
print(g.sort_values("ld_shows",ascending=False).head(15).to_string())
print(g[(g.fe_shows>=200)].sort_values("fe_win",ascending=False).head(10).to_string())
ev=fb.groupby("event_id").agg(n=("itemID","size"))
print("slate size mean",ev.n.mean())
print("decay by k (all items):",fb[fb.k<=6].groupby("k").clicked.mean().round(3).to_dict())
