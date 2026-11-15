import pandas as pd, numpy as np
lab=pd.read_parquet("lab.parquet"); cat=pd.read_csv("/home/user/ta/data/r2in/catalog.csv").set_index("itemID")
T0=1736812800
lab["day"]=(lab.timestamp-T0)//86400
H=["itm_80aaf0d0c7b07f6e4f37baa26c3e94ad","itm_7ad0c193ba7c002a8af2147ae346987b","itm_ec1704e050af0e1a5138d716efb34042","itm_034de95054a99da3614748f30778e6cd","itm_26ec3536f5917e5e62dce7312387e0d5","itm_7403b322f86b2f200b19832c34a6caf9"]
for h in H:
    d=lab[lab.itemID==h].groupby("day").clicked.agg(["size","sum"])
    print(h[:8],cat.loc[h].tolist() if h in cat.index else None, (cat.loc[h]-T0).div(86400).round(2).tolist()); print(d.T.to_string())
# overall item win rates in round: shown, click
r=lab[lab.day>=0]; g=r.groupby("itemID").clicked.agg(["size","sum"]); g["wr"]=g["sum"]/g["size"]
print(g.sort_values("sum",ascending=False).head(15))
p=lab[lab.day<0]; g=p.groupby("itemID").clicked.agg(["size","sum"]); g["wr"]=g["sum"]/g["size"]; g["users"]=p.groupby("itemID").user_id.nunique()
print(g.sort_values("sum",ascending=False).head(15))
print(g.sort_values("users",ascending=False).head(10))
