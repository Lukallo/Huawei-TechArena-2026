import pandas as pd, numpy as np
lab=pd.read_parquet("lab.parquet"); m=pd.read_parquet("m2.parquet")
T0=1736812800; R1=T0-5*86400
H={"80aa":"itm_80aaf0d0c7b07f6e4f37baa26c3e94ad","7ad0":"itm_7ad0c193ba7c002a8af2147ae346987b","ec17":"itm_ec1704e050af0e1a5138d716efb34042"}
lab=lab.sort_values("timestamp",kind="stable")
lab["exp"]=lab.groupby(["user_id","itemID"]).cumcount()
pre=lab[lab.timestamp<T0]
r1=pre[pre.timestamp>=R1]
evc=r1.groupby("event_id").clicked.transform("max")
fe=r1[(r1.exp==0)]
tr=pd.DataFrame({"fe_n":fe.groupby("user_id").size(),"fe_c":fe.groupby("user_id").clicked.sum()})
cl=pre[pre.clicked==1]
tr["ncl"]=cl.groupby("user_id").size(); tr["nd"]=cl.groupby("user_id").itemID.nunique()
tr["topc"]=cl.groupby(["user_id","itemID"]).size().groupby("user_id").max()
R1H=["itm_034de95054a99da3614748f30778e6cd","itm_26ec3536f5917e5e62dce7312387e0d5"]
tr["r1hit"]=cl[cl.itemID.isin(R1H)].groupby("user_id").size()
tr["nev1"]=r1.groupby("user_id").event_id.nunique(); tr["ncl1"]=r1[r1.clicked==1].groupby("user_id").size()
tr=tr.fillna(0); tr["fer"]=tr.fe_c/tr.fe_n.clip(lower=1); tr["tops"]=tr.topc/tr.ncl.clip(lower=1); tr["ctr1"]=tr.ncl1/tr.nev1.clip(lower=1)
tr.to_parquet("trait.parquet")
rows=[]
for nm,h in H.items():
    L=lab[lab.itemID==h]
    x=m.merge(L[["event_id","exp"]],on="event_id")
    x=x[(x.c==1)&(x.b!=h)&(x.exp==0)].copy(); x["H"]=x.ci==h; x["B"]=x.b==x.ci; x["h"]=nm; rows.append(x)
x=pd.concat(rows).drop(columns=["ncl","nev","topc"],errors="ignore").merge(tr,left_on="u",right_index=True,how="inner")
x=x[x.ncl>0]
print(len(x),x.H.mean(),x.B.mean())
def tab(col,bins):
    g=x.groupby(pd.cut(x[col],bins,include_lowest=True)).agg(n=("H","size"),H=("H","mean"),B=("B","mean")); print(col); print(g.round(3).T.to_string())
tab("fer",[0,0.02,0.05,0.1,0.2,0.4,1]); tab("r1hit",[-1,0,1,2,5,100]); tab("tops",[0,0.3,0.5,0.7,0.9,1]); tab("nd",[0,1,2,4,8,100]); tab("ctr1",[0,0.2,0.4,0.6,0.8,1]); tab("ncl",[0,1,3,6,12,30,1000]); tab("fe_c",[-1,0,1,2,4,8,100])
