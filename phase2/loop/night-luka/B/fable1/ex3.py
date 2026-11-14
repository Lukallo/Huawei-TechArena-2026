import pandas as pd, numpy as np
D="C:/Users/luka/Documents/Huawei/"
inp=f"{D}phase-2-round-2-input/"
fb=pd.read_parquet(inp+"feedback_long.parquet"); lab=pd.read_parquet("lab2.parquet"); m=pd.read_parquet("m2.parquet")
t0=m.timestamp.min()
w=fb[(fb.timestamp>=t0-5*86400)&(fb.clicked==1)]
pop=w.itemID.value_counts(); rank={i:n for n,i in enumerate(pop.index)}
lab["rk"]=lab.itemID.map(rank).fillna(9999).astype(int)
for seg in ["0clk","1clk","2-3clk","4-7"]:
    s=m[m.seg==seg]; L=lab[lab.rowid.isin(s.rowid)]
    # user's own history: shown counts and click counts per item
    h=fb[fb.user_id.isin(s.user_id)].groupby(["user_id","itemID"]).agg(sh=("clicked","size"),cl=("clicked","sum"),lastsh=("timestamp","max")).reset_index()
    L=L.merge(h,on=["user_id","itemID"],how="left").fillna({"sh":0,"cl":0})
    L["shb"]=pd.cut(L.sh,[-1,0,2,5,10,100]).astype(str); L["clb"]=pd.cut(L.cl,[-1,0,1,3,100]).astype(str)
    print("==",seg,"rows",len(s),"clicked",int(s.c.sum()))
    g=L.groupby(["clb","shb"]).agg(shown=("clicked","size"),ctr=("clicked","mean")).round(3); print(g.to_string())
    g=L[L.cl==0].assign(r=L.rk.clip(upper=30)).groupby(["r","shb"]).agg(shown=("clicked","size"),clk=("clicked","sum"),ctr=("clicked","mean")).round(3); print(g[g.shown>150].to_string())
