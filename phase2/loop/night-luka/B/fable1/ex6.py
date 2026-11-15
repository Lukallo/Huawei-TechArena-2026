import pandas as pd, numpy as np
D="C:/Users/luka/Documents/Huawei/"
fb=pd.read_parquet(f"{D}phase-2-round-2-input/feedback_long.parquet"); cat=pd.read_parquet(f"{D}phase-2-round-2-input/catalog.parquet").set_index("itemID")
L=pd.read_parquet("cand2.parquet"); pd.set_option("display.width",250)
tl=fb.timestamp.min()+3*86400
ck=fb[fb.clicked==1]
uc=ck.groupby(["user_id","itemID"]).agg(cl=("clicked","size"),last=("timestamp","max"),cl_r1=("timestamp",lambda s:(s>=tl).sum())).reset_index()
uc["vt"]=uc.itemID.map(cat.valid_to); 
c=L[L.clicked==1].copy()
c["cat"]=np.where(c.u_cl.fillna(0)>0,"prev_clicked",np.where(c.u_sh.fillna(0)>0,"seen_unclicked","never_seen"))
o=L[L.is_ours==1][["rowid","u_cl","u_sh"]].rename(columns={"u_cl":"o_cl","u_sh":"o_sh"})
c=c.merge(o,on="rowid",how="left")
c["ours_cat"]=np.where(c.o_cl.fillna(0)>0,"prev_clicked",np.where(c.o_sh.fillna(0)>0,"seen_unclicked","never_seen"))
for seg in ("1clk","2-3clk","4-7","8+"):
    s=c[c.seg==seg]
    print("==",seg,len(s)); print(pd.crosstab(s["cat"],s.ours_cat,normalize="all").round(3).to_string()); print(s.groupby("cat").hit.agg(["size","mean"]).round(3).to_string())
    print(" by k:",s.groupby(pd.cut(s.k,[-1,0,2,5,9,14]),observed=True).hit.mean().round(3).to_dict())
    print(" never_seen share by k:",s.groupby(pd.cut(s.k,[-1,0,2,5,9,14]),observed=True).apply(lambda d:(d["cat"]=="never_seen").mean()).round(3).to_dict())
    ns=s[s["cat"]=="never_seen"]; print(" never_seen clicked items top (rk5,share):",[(int(r) if r==r else -1,round(v,3)) for r,v in ns.rk5.value_counts(normalize=True,dropna=False).head(6).items()])
