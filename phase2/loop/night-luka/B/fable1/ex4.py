import pandas as pd, numpy as np
D="C:/Users/luka/Documents/Huawei/"
fb=pd.read_parquet(f"{D}phase-2-round-1-input/feedback_long.parquet")
fb["pos"]=fb.groupby("event_id").cumcount(); fb["n"]=fb.groupby("event_id").itemID.transform("size")
print(fb.groupby(["n","pos"]).clicked.agg(["size","mean"]).round(3).head(15).to_string())
print("event click rate by n", fb.groupby("event_id").agg(n=("n","first"),c=("clicked","max")).groupby("n").c.agg(["size","mean"]).round(3).to_dict())
# split-half reliability of item ctr (by user hash) -> global quality?
import hashlib
h=fb.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
a=fb[h==0].groupby("itemID").clicked.agg(["size","sum"]); b=fb[h==1].groupby("itemID").clicked.agg(["size","sum"])
j=a.join(b,lsuffix="a",rsuffix="b",how="inner"); j=j[(j.sizea>=25)&(j.sizeb>=25)]
print("items",len(j),"split-half corr of ctr",np.corrcoef(j.suma/j.sizea,j.sumb/j.sizeb)[0,1].round(3))
it=fb.groupby("itemID").clicked.agg(["size","sum"]); it["ctr"]=it["sum"]/it["size"]
print("impressions bimodal?",np.histogram(it["size"],bins=[0,5,15,25,40,60,80,120])[0])
big=it[it["size"]>=40]; print("ctr dist of well-shown items",big.ctr.quantile([.01,.1,.25,.5,.75,.9,.99]).round(3).to_dict(), "expected binom sd",np.sqrt(.083*.917/big["size"].mean()).round(3),"obs",big.ctr.std().round(3))
# user-specific: does user click-rate explain? item ctr vs competitor
# R2 input: the items on new-user slates in R2
fb2=pd.read_parquet(f"{D}phase-2-round-2-input/feedback_long.parquet"); t1=fb.timestamp.max()
w=fb2[(fb2.timestamp>=fb2.timestamp.max()-5*86400)&(fb2.clicked==1)].itemID.value_counts()
for rk in (0,1,2,3,4,5,6,7,29,30):
    i=w.index[rk]; print("r2rank",rk,"logging sh/cl",it["size"].get(i),it["sum"].get(i),"rank by logging clicks",int((it["sum"]>it["sum"].get(i,0)).sum()))
it["eb"]=(it["sum"]+0.083*20)/(it["size"]+20)
print(it.sort_values("eb",ascending=False).head(12).round(3).to_string(index=False))
