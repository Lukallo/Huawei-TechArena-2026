import pandas as pd, numpy as np
L=pd.read_parquet("cand2.parquet")
pd.set_option("display.width",250)
for seg in ("0clk","new"):
    s=L[L.seg==seg]; nrow=s.rowid.nunique()
    g=s.groupby("itemID").agg(rk5=("rk5","first"),on=("clicked","size"),clk=("clicked","sum"),u_sh=("u_sh","mean"),l_sh=("l_sh","first"),l_cl=("l_cl","first"),f_sh=("f_sh","first"),f_cl=("f_cl","first"),i_sh5=("i_sh5","first"),i_cl5=("i_cl5","first"),rem0=("valid_to","first"),ours=("is_ours","sum"))
    g["share"]=g.clk/nrow; g["ctr_on"]=g.clk/g.on; g["rem0"]=(g.rem0-L.timestamp.min()+L.tt.min())/86400
    print(seg,"clicked rows",nrow); print(g.sort_values("on",ascending=False).head(14).reset_index(drop=True).round(3).to_string())
s=L[L.seg=="0clk"]
print(s.groupby("user_id").agg(nev=("nev","first")).nev.value_counts().to_dict())
print("clicked item: prev shown to user?",s[s.clicked==1].u_sh.fillna(0).clip(upper=3).value_counts(normalize=True).round(3).to_dict())
print("by k: n clicked rows",s.drop_duplicates("rowid").groupby(pd.cut(s.drop_duplicates("rowid").k,[-1,0,2,5,9,14])).agg(n=("hit","size"),cur=("hit","mean")).round(3).to_string())
