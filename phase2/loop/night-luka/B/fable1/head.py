import pandas as pd, numpy as np, hashlib, lightgbm as lgb
D="C:/Users/luka/Documents/Huawei/"
inp=f"{D}phase-2-round-2-input/"
fb=pd.read_parquet(inp+"feedback_long.parquet"); cat=pd.read_parquet(inp+"catalog.parquet"); lab=pd.read_parquet("lab2.parquet"); m=pd.read_parquet("m2.parquet")
t0=m.timestamp.min(); tl=fb.timestamp.min()+3*86400
it=fb.groupby("itemID").agg(i_sh=("clicked","size"),i_cl=("clicked","sum"))
w=fb[fb.timestamp>=t0-5*86400].groupby("itemID").agg(i_sh5=("clicked","size"),i_cl5=("clicked","sum"),i_nu5=("user_id","nunique"))
lg=fb[fb.timestamp<tl].groupby("itemID").agg(l_sh=("clicked","size"),l_cl=("clicked","sum"))
fbs=fb.sort_values("timestamp")
first=fbs.drop_duplicates(["user_id","itemID"]).groupby("itemID").agg(f_sh=("clicked","size"),f_cl=("clicked","sum"))
ui=fb.groupby(["user_id","itemID"]).agg(u_sh=("clicked","size"),u_cl=("clicked","sum"),u_last=("timestamp","max")).reset_index()
uc=fb[fb.clicked==1].groupby(["user_id","itemID"]).timestamp.max().rename("u_lastcl").reset_index()
L=lab[["rowid","user_id","timestamp","itemID","clicked"]].merge(m[["rowid","k","nev","ncl","seg","c","ours","hit"]],on="rowid")
L=L[L.c==1]
for d in (it,w,lg,first): L=L.merge(d,left_on="itemID",right_index=True,how="left")
L=L.merge(ui,on=["user_id","itemID"],how="left").merge(uc,on=["user_id","itemID"],how="left").merge(cat,on="itemID",how="left")
L["rk5"]=L.i_cl5.rank(method="dense",ascending=False)
L["l_ctr"]=(L.l_cl+1.6)/(L.l_sh+20); L["f_ctr"]=(L.f_cl+1.6)/(L.f_sh+20)
L["since_sh"]=L.timestamp-L.u_last; L["since_cl"]=L.timestamp-L.u_lastcl; L["tt"]=L.timestamp-t0; L["rem"]=L.valid_to-L.timestamp
L=L.sort_values(["user_id","timestamp"])
rt=L.drop_duplicates("rowid")[["rowid","user_id","timestamp"]]; rt["gap"]=rt.groupby("user_id").timestamp.diff(); L=L.merge(rt[["rowid","gap"]],on="rowid")
L["n"]=L.groupby("rowid").itemID.transform("size"); L["hour"]=(L.timestamp%86400)//3600
L["u_clshare"]=L.u_cl/L.ncl.clip(lower=1); L["u_ctr"]=L.u_cl/L.u_sh
L["is_ours"]=(L.itemID==L.ours).astype(int)
feats=["i_sh","i_cl","i_sh5","i_cl5","i_nu5","l_ctr","f_ctr","f_sh","u_sh","u_cl","since_sh","since_cl","tt","rem","gap","n","hour","k","nev","ncl","u_clshare","u_ctr","rk5"]
L["half"]=L.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
L.to_parquet("cand2.parquet")
def run(feats,tag,rounds=300):
    L["p"]=0.0
    for h in (0,1):
        tr=L[L.half!=h]; te=L[L.half==h]
        md=lgb.train(dict(objective="binary",learning_rate=0.05,num_leaves=31,min_data_in_leaf=50,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.8,verbose=-1,num_threads=4),lgb.Dataset(tr[feats],tr.clicked),rounds)
        L.loc[L.half==h,"p"]=md.predict(te[feats])
        if h==0: print(dict(sorted(zip(feats,md.feature_importance("gain").round(0)),key=lambda z:-z[1])[:10]))
    best=L.loc[L.groupby("rowid").p.idxmax()]
    r=best.groupby("seg").agg(n=("clicked","size"),oracle_cv=("clicked","mean"),cur=("hit","mean")).round(4)
    r["gain_total_pts"]=((r.oracle_cv-r.cur)*r.n/len(best)*100).round(2)
    print(tag,"overall",best.clicked.mean().round(4),"cur",best.hit.mean().round(4)); print(r.to_string())
run(feats,"ALL feats")
run([f for f in feats if not f.startswith("u_") and f not in("since_sh","since_cl","nev","ncl")],"no user-item feats")
