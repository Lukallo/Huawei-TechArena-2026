import pandas as pd, numpy as np, zlib
lab=pd.read_parquet("lab.parquet").sort_values("timestamp",kind="stable"); m=pd.read_parquet("m2.parquet")
cat=pd.read_csv("/home/user/ta/data/r2in/catalog.csv")
T0=1736812800
new=set(cat[cat.valid_from>T0].itemID); r=lab[lab.timestamp>=T0]
print("mid-round new items",len(new),"shown rows",r.itemID.isin(new).sum(),"clicks",r[r.itemID.isin(new)].clicked.sum())
H=["itm_80aaf0d0c7b07f6e4f37baa26c3e94ad","itm_7ad0c193ba7c002a8af2147ae346987b","itm_ec1704e050af0e1a5138d716efb34042"]
g=lab.groupby(["user_id","itemID"]); lab["exp"]=g.cumcount(); lab["pcl"]=g.clicked.cumsum()-lab.clicked
pre=lab[lab.timestamp<T0]
st=pre.groupby(["user_id","itemID"]).clicked.agg(bs="size",bc="sum").reset_index()
# trailing misses of b: shows since last click
pre2=pre.copy(); pre2["cs"]=pre2.groupby(["user_id","itemID"]).clicked.cumsum()
tm=pre2.groupby(["user_id","itemID"]).apply(lambda d:(d.cs==d.cs.iloc[-1]).sum()-(1 if d.cs.iloc[-1]>0 else 0),include_groups=False).rename("tm").reset_index()
m=m.merge(st,left_on=["u","b"],right_on=["user_id","itemID"],how="left").drop(columns=["user_id_y","itemID"],errors="ignore").merge(tm,left_on=["u","b"],right_on=["user_id","itemID"],how="left")
m=m[m.bc>0]
rows=[]
for h in H:
    L=lab[(lab.itemID==h)&(lab.exp==0)&(lab.timestamp>=T0)]
    x=m.merge(L[["event_id"]],on="event_id"); x=x[x.b!=h].copy(); x["Hc"]=(x.ci==h); x["Bc"]=(x.b==x.ci); rows.append(x)
x=pd.concat(rows); x["half"]=[zlib.crc32(u.encode())%2 for u in x.u]
print(len(x),"rows; per-row P(H)",x.Hc.mean(),"P(B)",x.Bc.mean(),"b_on",x.b_on.mean())
x["wr"]=x.bc/x.bs
def tab(key):
    t=x.groupby([key,"half"]).agg(n=("Hc","size"),H=("Hc","mean"),B=("Bc","mean")).unstack("half"); print(t.round(3).to_string())
x["tmb"]=x.tm.clip(upper=5); x["bcb"]=x.bc.clip(upper=4); x["wrb"]=pd.cut(x.wr,[0,.1,.2,.35,.5,1])
tab("tmb"); tab("bcb"); tab("wrb")
y=x[(x.bc==1)]; print(y.groupby(["tmb","half"]).agg(n=("Hc","size"),H=("Hc","mean"),B=("Bc","mean")).unstack("half").round(3).to_string())
x.to_parquet("x_gate.parquet")
