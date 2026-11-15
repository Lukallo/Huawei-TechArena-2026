import pandas as pd, numpy as np
lab=pd.read_parquet("lab.parquet").sort_values("timestamp",kind="stable")
T0=1736812800
g=lab.groupby(["user_id","itemID"])
lab["exp"]=g.cumcount(); lab["pcl"]=g.clicked.cumsum()-lab.clicked
lab["evc"]=lab.groupby("event_id").clicked.transform("max")
lab["rnd"]=lab.timestamp>=T0
x=lab[(lab.pcl==1)&(lab.evc==1)]   # shown again after exactly one prior click, in a clicked event
for r in [False,True]:
    y=x[x.rnd==r]; s=y.groupby("itemID").clicked.agg(["size","mean"]); 
    print("rnd",r,"overall",y.clicked.mean(),len(y)); print(s.sort_values("size",ascending=False).head(12).round(3))
# stability: item stickiness pre vs round for items with >=30 both
a=x[~x.rnd].groupby("itemID").clicked.agg(["size","mean"]); b=x[x.rnd].groupby("itemID").clicked.agg(["size","mean"])
j=a.join(b,lsuffix="_p",rsuffix="_r",how="inner"); j=j[(j.size_p>=30)&(j.size_r>=30)]
print(len(j), np.corrcoef(j.mean_p,j.mean_r)[0,1]); print(j.describe().round(3))
