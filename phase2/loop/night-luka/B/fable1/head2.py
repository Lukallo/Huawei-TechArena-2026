import pandas as pd, numpy as np, hashlib, lightgbm as lgb
D="C:/Users/luka/Documents/Huawei/"
inp=f"{D}phase-2-round-2-input/"
fb=pd.read_parquet(inp+"feedback_long.parquet"); cat=pd.read_parquet(inp+"catalog.parquet"); lab=pd.read_parquet("lab2.parquet"); m=pd.read_parquet("m2.parquet")
t0=m.timestamp.min(); tl=fb.timestamp.min()+3*86400
fb["r1"]=(fb.timestamp>=tl).astype(int)
ui=fb.groupby(["user_id","itemID"]).agg(sh=("clicked","size"),cl=("clicked","sum"),last_sh=("timestamp","max"),sh_r1=("r1","sum")).reset_index()
c1=fb[fb.clicked==1].groupby(["user_id","itemID"]).agg(last_cl=("timestamp","max"),first_cl=("timestamp","min"),cl_r1=("r1","sum")).reset_index()
ui=ui.merge(c1,on=["user_id","itemID"]); 
# misses after last click
f2=fb.merge(c1[["user_id","itemID","last_cl"]],on=["user_id","itemID"]); ms=f2[f2.timestamp>f2.last_cl].groupby(["user_id","itemID"]).size().rename("miss_after").reset_index()
ui=ui.merge(ms,on=["user_id","itemID"],how="left").fillna({"miss_after":0})
it=fb.groupby("itemID").agg(i_sh=("clicked","size"),i_cl=("clicked","sum"),i_nu=("user_id","nunique")); lg=fb[fb.r1==0].groupby("itemID").agg(l_sh=("clicked","size"),l_cl=("clicked","sum"))
ui=ui.merge(it,left_on="itemID",right_index=True).merge(lg,left_on="itemID",right_index=True,how="left").merge(cat,on="itemID")
ui["urank_cl"]=ui.groupby("user_id").cl.rank(ascending=False,method="min"); ui["urank_rec"]=ui.groupby("user_id").last_cl.rank(ascending=False,method="min")
ui["u_n"]=ui.groupby("user_id").itemID.transform("size"); ui["u_cltot"]=ui.groupby("user_id").cl.transform("sum"); ui["u_clmax"]=ui.groupby("user_id").cl.transform("max")
C=m[m.c==1][["rowid","user_id","timestamp","k","nev","ncl","seg","ci","ours","hit"]].merge(ui,on="user_id")
C=C[(C.valid_from<=C.timestamp)&(C.timestamp<C.valid_to)]
C["y"]=(C.itemID==C.ci).astype(int); C["since_cl"]=C.timestamp-C.last_cl; C["since_sh"]=C.timestamp-C.last_sh; C["tt"]=C.timestamp-t0; C["rem"]=C.valid_to-C.timestamp
C["ctr"]=C.cl/C.sh; C["l_ctr"]=(C.l_cl+1.6)/(C.l_sh+20); C["share"]=C.cl/C.u_cltot; C["is_ours"]=(C.itemID==C.ours).astype(int)
C["half"]=C.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
feats=["sh","cl","sh_r1","cl_r1","miss_after","i_sh","i_cl","i_nu","l_ctr","urank_cl","urank_rec","u_n","u_cltot","u_clmax","since_cl","since_sh","tt","rem","ctr","share","k","nev","is_ours"]
C.to_parquet("candk2.parquet")
C["p"]=0.0
for h in (0,1):
    tr=C[C.half!=h]
    md=lgb.train(dict(objective="binary",learning_rate=0.05,num_leaves=31,min_data_in_leaf=50,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.8,verbose=-1,num_threads=4),lgb.Dataset(tr[feats],tr.y),400)
    C.loc[C.half==h,"p"]=md.predict(C.loc[C.half==h,feats])
    if h==0: print(dict(sorted(zip(feats,md.feature_importance("gain").round(0)),key=lambda z:-z[1])[:12]))
best=C.loc[C.groupby("rowid").p.idxmax()][["rowid","itemID","y"]]
mm=m[m.c==1].merge(best,on="rowid",how="left"); mm["new_hit"]=np.where(mm.y.notna(),mm.y,mm.hit).astype(float)
r=mm.groupby("seg").agg(n=("hit","size"),cur=("hit","mean"),cvmodel=("new_hit","mean")); r["gain_total"]=(r.cvmodel-r.cur)*r.n/len(mm)*100
print(r.round(4).to_string()); print("overall",mm.hit.mean(),mm.new_hit.mean())
# simple rules
for name,key,asc in (("count",["cl","last_cl"],False),("recent",["last_cl"],False),("r1count",["cl_r1","cl","last_cl"],False),("ctr",["ctr","cl"],False)):
    b=C.sort_values(key,ascending=asc).drop_duplicates("rowid")[["rowid","y"]]
    q=m[m.c==1].merge(b,on="rowid",how="left"); q["nh"]=np.where(q.y.notna(),q.y,q.hit).astype(float)
    print(name,q.groupby("seg").nh.mean().round(4).to_dict(),"overall",q.nh.mean().round(4))
