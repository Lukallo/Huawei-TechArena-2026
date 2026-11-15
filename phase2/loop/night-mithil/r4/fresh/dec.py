import pandas as pd, numpy as np
lab=pd.read_parquet("lab.parquet"); m=pd.read_parquet("m.parquet")
T0=1736812800
m=m.drop_duplicates("rowid").sort_values(["u","t"]); m["k"]=m.groupby("u").cumcount()
m["day"]=(m.t-T0)//86400
pre=lab[lab.timestamp<T0]
pc=pre[pre.clicked==1].groupby(["user_id","itemID"]).size().rename("pc").reset_index()
ps=pre.groupby(["user_id","itemID"]).size().rename("ps").reset_index()
nprev=pre.groupby("user_id").event_id.nunique().rename("nev"); ncl=pre[pre.clicked==1].groupby("user_id").size().rename("ncl")
m=m.merge(nprev,left_on="u",right_index=True,how="left").merge(ncl,left_on="u",right_index=True,how="left").fillna({"nev":0,"ncl":0})
c=m[m.c==1].copy(); c["hit"]=c.b==c.ci
c=c.merge(pc,left_on=["u","ci"],right_on=["user_id","itemID"],how="left").drop(columns=["user_id_y","itemID"],errors="ignore")
c=c.merge(ps,left_on=["u","ci"],right_on=["user_id","itemID"],how="left")
c["cat"]=np.where(c.pc>0,"pastclick",np.where(c.ps>0,"shown_noclick","unseen"))
print(c.groupby("cat").agg(n=("hit","size"),hit=("hit","mean")))
print(c.groupby("k").agg(n=("hit","size"),hit=("hit","mean"),o=("o_on","mean")).T.round(3))
print(c.groupby("day").agg(n=("hit","size"),hit=("hit","mean")))
print(c.groupby("n").agg(nn=("hit","size"),hit=("hit","mean")))
c["seg"]=np.where(c.nev==0,"new",np.where(c.ncl==0,"hist_noclick","warm"))
print(c.groupby("seg").agg(n=("hit","size"),hit=("hit","mean")))
print(pd.crosstab(c.seg,c.cat))
# in-round: was clicked item clicked earlier in round by same user
rc=m[m.c==1][["u","t","ci"]]
c["prev_inround"]=[False]*len(c)
d={}
fl=[]
for u,t,ci in zip(c.u,c.t,c.ci):
    s=d.setdefault(u,set()); fl.append(ci in s); s.add(ci)
c["prev_inround"]=fl
print(c.groupby(["cat","prev_inround"]).agg(n=("hit","size"),hit=("hit","mean")))
# top clicked items in miss/unseen
mi=c[(~c.hit)&(c.cat!="pastclick")]
print(mi.ci.value_counts().head(15)); print(len(mi), mi.ci.nunique())
print(c[c.seg=="new"].ci.value_counts().head(8)); print(c[c.seg=="new"].b.value_counts().head(5))
c.to_parquet("c.parquet"); m.to_parquet("m2.parquet")
