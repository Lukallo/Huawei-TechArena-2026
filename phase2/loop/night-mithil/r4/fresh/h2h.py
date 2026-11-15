import pandas as pd, numpy as np
lab=pd.read_parquet("lab.parquet"); m=pd.read_parquet("m2.parquet")
T0=1736812800
H={"80aa":"itm_80aaf0d0c7b07f6e4f37baa26c3e94ad","7ad0":"itm_7ad0c193ba7c002a8af2147ae346987b","ec17":"itm_ec1704e050af0e1a5138d716efb34042","034d":"itm_034de95054a99da3614748f30778e6cd"}
lab=lab.sort_values("timestamp",kind="stable")
pre=lab[lab.timestamp<T0]
top=pre[pre.clicked==1].groupby(["user_id","itemID"]).size().groupby("user_id").max().rename("topc")
m=m.merge(top,left_on="u",right_index=True,how="left").fillna({"topc":0})
m["tc"]=m.topc.clip(upper=4)
for nm,h in H.items():
    L=lab[lab.itemID==h].copy()
    L["exp"]=L.groupby("user_id").cumcount()           # prior exposures
    L["pcl"]=L.groupby("user_id").clicked.cumsum()-L.clicked
    x=m.merge(L[["event_id","exp","pcl"]],on="event_id")
    x=x[(x.c==1)&(x.b!=h)]
    x["H"]=x.ci==h; x["B"]=x.b==x.ci
    x["e"]=x.exp.clip(upper=6)
    print("==",nm,len(x))
    y=x[x.pcl==0]
    print(y.groupby("e").agg(n=("H","size"),H=("H","mean"),B=("B","mean")).round(3).T.to_string())
    print(y[y.e==0].groupby("tc").agg(n=("H","size"),H=("H","mean"),B=("B","mean")).round(3).T.to_string())
    print(y[y.e==0].groupby("k").agg(n=("H","size"),H=("H","mean"),B=("B","mean")).round(3).T.to_string())
