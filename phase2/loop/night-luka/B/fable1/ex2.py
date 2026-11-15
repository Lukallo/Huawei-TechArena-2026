import pandas as pd, numpy as np, hashlib
D="C:/Users/luka/Documents/Huawei/"
r=2
inp=f"{D}phase-2-round-{r}-input/"
fb=pd.read_parquet(inp+"feedback_long.parquet"); x=pd.read_parquet(inp+"x_pred.parquet"); cat=pd.read_parquet(inp+"catalog.parquet")
lab=pd.read_parquet(f"lab{r}.parquet")
p=pd.read_csv("C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r3test2/p_miss.csv").rename(columns={"itemID":"ours"})
t0=x.timestamp.min()
w=fb[(fb.timestamp>=t0-5*86400)&(fb.clicked==1)]
pop=w.itemID.value_counts(); rank={i:n for n,i in enumerate(pop.index)}
cat=cat.set_index("itemID")
for i in pop.index[:8]: print(rank[i], pop[i], (cat.valid_from[i]-t0)/86400, round((cat.valid_to[i]-t0)/86400,2))
us=fb.groupby("user_id").agg(nev=("event_id","nunique"),ncl=("clicked","sum"),last=("timestamp","max"))
x=x.merge(us,left_on="user_id",right_index=True,how="left").fillna({"nev":0,"ncl":0})
x=x.sort_values(["user_id","timestamp"]); x["k"]=x.groupby("user_id").cumcount()
ev=lab.groupby("rowid").agg(c=("clicked","max"),n=("itemID","size"))
ck=lab[lab.clicked==1][["rowid","itemID"]].rename(columns={"itemID":"ci"})
m=x.merge(ev,on="rowid").merge(ck,on="rowid",how="left").merge(p,on="rowid",how="left")
m["hit"]=(m.ours==m.ci)
m["ours_rk"]=m.ours.map(rank).fillna(9999)
on=lab.merge(p,on="rowid"); on=on[on.itemID==on.ours].rowid
m["onslate"]=m.rowid.isin(on)
m["seg"]=np.where(m.nev==0,"new",np.where(m.ncl==0,"0clk",np.where(m.ncl<=1,"1clk",np.where(m.ncl<=3,"2-3clk",np.where(m.ncl<=7,"4-7","8+")))))
c=m[m.c==1]
print(m.groupby("seg").agg(rows=("rowid","size"),clickrate=("c","mean"),onslate=("onslate","mean"),nev=("nev","mean")).round(3))
print(c.groupby("seg").agg(crows=("rowid","size"),hit=("hit","mean"),ours_is_pop0or1=("ours_rk",lambda s:(s<=1).mean())).round(3))
print("total",c.hit.mean())
m.to_parquet("m2.parquet")
z=m[m.seg=="0clk"]; print("0clk users",z.user_id.nunique(), z.nev.describe().round(1).to_dict())
print(c[c.seg=="0clk"].assign(pk=lambda d:d.ours_rk.clip(upper=10)).groupby("pk").hit.agg(["size","mean"]))
