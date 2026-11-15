import pandas as pd, numpy as np
c=pd.read_parquet("c.parquet")
n=c[c.seg=="new"].copy()
n["bi"]=n.b.str[4:8]; n["cc"]=n.ci.str[4:8]
top=n.cc.value_counts().index[:5]
n["cc"]=n.cc.where(n.cc.isin(top),"oth")
print(pd.crosstab(n.bi,n.cc))
print(pd.crosstab(n.day,n.bi)); print(pd.crosstab(n.k,n.bi).T)
print(pd.crosstab(n.k,n.cc,normalize="index").round(2).T.to_string())
print(pd.crosstab(n.day,n.cc,normalize="index").round(2).T.to_string())
w=c[c.seg!="new"].copy(); w["cc"]=w.ci.str[4:8]; w["cc"]=w.cc.where(w.cc.isin(top),"oth")
print(pd.crosstab(w.k,w.cc,normalize="index").round(3).T.to_string())
m=pd.read_parquet("m2.parquet"); print(m.groupby("n").c.agg(["size","mean"]).T.round(3).to_string())
print(m.groupby("k").c.agg(["size","mean"]).T.round(3).to_string())
