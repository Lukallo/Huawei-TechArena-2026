import pandas as pd, numpy as np
c1=pd.read_csv("C:/ta/data/r1in/catalog.csv").set_index("itemID"); c2=pd.read_csv("r2in/catalog.csv").set_index("itemID")
R1=1736380800; R0=1736812800
print(len(c1), len(c2), "common", len(c1.index.intersection(c2.index)))
print("r1 vf rel days", ((c1.valid_from-R1)/86400).describe().round(2).to_dict()); print("r1 vt rel", ((c1.valid_to-R1)/86400).describe().round(2).to_dict())
print("r2 vt rel", ((c2.valid_to-R0)/86400).describe().round(2).to_dict())
for h in ["itm_034de95054a99da3614748f30778e6cd","itm_26ec3536f5917e5e62dce7312387e0d5","itm_80aaf0d0c7b07f6e4f37baa26c3e94ad","itm_7ad0c193ba7c002a8af2147ae346987b","itm_ec1704e050af0e1a5138d716efb34042"]:
    print(h[-6:], "r1:", (c1.loc[h].values-R1)/86400 if h in c1.index else None, "r2:", (c2.loc[h].values-R0)/86400)
print("r2 vt==end share", (c2.valid_to==R0+5*86400).mean(), "vf==R0 share", (c2.valid_from==R0).mean())
# items in r1 catalog with vt == r1 end: how many are in r2 catalog?
e=c1[c1.valid_to==R1+5*86400].index; print("r1 vt==end:", len(e), "of which in r2:", len(e.intersection(c2.index)))
e=c1[c1.valid_to<R1+5*86400].index; print("r1 vt<end:", len(e), "of which in r2:", len(e.intersection(c2.index)))
fb=pd.read_parquet("r2in/feedback_long.parquet", columns=["user_id","timestamp"])
print("pre users", fb[fb.timestamp<R1].user_id.nunique(), "r1 users", fb[fb.timestamp>=R1].user_id.nunique(), "pre ts range days before R1", (R1-fb.timestamp.min())/86400)
