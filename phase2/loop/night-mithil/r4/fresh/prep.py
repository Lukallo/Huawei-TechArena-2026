import pandas as pd, numpy as np
D="/home/user/ta/data/"
lab=pd.read_csv(D+"r2lab/phase-2-round-2-labels.csv")
lab.to_parquet("lab.parquet")
x=pd.read_csv(D+"r2in/x_pred.csv")
cat=pd.read_csv(D+"r2in/catalog.csv")
T0=1736812800
print(lab.timestamp.min(),lab.timestamp.max(),lab.event_id.nunique())
pre=lab[lab.timestamp<T0]; rnd=lab[lab.timestamp>=T0]
print("pre ev",pre.event_id.nunique(),"rnd ev",rnd.event_id.nunique(), "rnd users",rnd.user_id.nunique())
ev=rnd.groupby("event_id").agg(u=("user_id","first"),t=("timestamp","first"),n=("itemID","size"),c=("clicked","max")).reset_index()
print(ev.n.describe(), ev.c.mean())
m=ev.merge(x,left_on=["u","t"],right_on=["user_id","timestamp"],how="left")
print("matched x_pred",m.rowid.notna().sum(), len(ev))
print(pre.groupby("event_id").size().describe())
print("catalog",len(cat),cat.valid_from.value_counts().head(8),cat.valid_to.value_counts().head(8))
# rnd items in catalog?
print("rnd shown items in cat", rnd.itemID.isin(cat.itemID).mean(), rnd.itemID.nunique())
b=pd.read_csv("../../r3/q6b/offers/def_c152.csv").rename(columns={"itemID":"b"})
o=pd.read_csv(D+"r2_ours_submitted_model_r2ad.csv").rename(columns={"itemID":"o"})
ck=rnd[rnd.clicked==1][["event_id","itemID"]].rename(columns={"itemID":"ci"})
m=m.merge(ck,on="event_id",how="left").merge(b,on="rowid").merge(o,on="rowid")
sl=rnd.groupby("event_id").itemID.agg(set).rename("S")
m=m.merge(sl,on="event_id")
m["b_on"]=[bb in s for bb,s in zip(m.b,m.S)]
m["o_on"]=[bb in s for bb,s in zip(m.o,m.S)]
c=m[m.c==1]
print("clicked",len(c),"base hit",(c.b==c.ci).mean(),"ours hit",(c.o==c.ci).mean(),"b on slate",m.b_on.mean(),"o_on",m.o_on.mean(), "b==o",(m.b==m.o).mean())
print("hit | b on slate",(c.b==c.ci)[c.b_on].mean(),"share b_on among clicked",c.b_on.mean())
m.drop(columns="S").to_parquet("m.parquet")
