import pandas as pd, numpy as np
B="C:/Users/luka/Documents/Huawei/"
r=2
inp=f"{B}phase-2-round-{r}-input/"
h=pd.read_parquet(inp+"feedback_long.parquet"); x=pd.read_csv(inp+"x_pred.csv"); cat=pd.read_csv(inp+"catalog.csv").set_index("itemID")
lab=pd.read_parquet(f"lab{r}.parquet")
p=pd.read_csv("C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/day0/p_early36_altA.csv").rename(columns={"itemID":"ours"})
t0=x.timestamp.min()
ui=h.groupby(["user_id","itemID"]).agg(c=("clicked","sum"),s=("clicked","size"),last=("timestamp","max")).reset_index()
ui=ui.join(cat,on="itemID")
ev=lab.groupby("rowid").agg(user_id=("user_id","first"),t=("timestamp","first"),n=("itemID","size"),clk=("clicked","max")).reset_index()
ck=lab[lab.clicked==1][["rowid","itemID"]].rename(columns={"itemID":"ci"})
ev=ev.merge(ck,on="rowid",how="left").merge(p,on="rowid")
on=lab.merge(p,on="rowid"); on=on[on.itemID==on.ours].rowid
ev["onslate"]=ev.rowid.isin(on)
# valid past clicks per row
pc=ui[ui.c>0][["user_id","itemID","c","s","valid_to"]]
mm=ev[["rowid","user_id","t"]].merge(pc,on="user_id"); mm=mm[mm.valid_to>mm.t]
ev["npc"]=ev.rowid.map(mm.groupby("rowid").size()).fillna(0)
ev["known"]=ev.user_id.isin(h.user_id)
ev["day"]=(ev.t-t0)//86400
ev=ev.sort_values(["user_id","t"]); ev["k"]=ev.groupby("user_id").cumcount()
# category of clicked item
key=set(zip(ui.user_id,ui.itemID)); keyc=set(zip(pc.user_id,pc.itemID))
c=ev[(ev.clk==1)].copy()
c["hit"]=c.ours==c.ci
c["ci_pastclick"]=[(u,i) in keyc for u,i in zip(c.user_id,c.ci)]
c["ci_seen"]=[(u,i) in key for u,i in zip(c.user_id,c.ci)]
# in-round earlier click
seen={};prev=[];first={}
for u,i in zip(c.user_id,c.ci):
    prev.append((u,i) in seen); seen[(u,i)]=1
c["ci_inround"]=prev
g=c[c.npc>0]
print("rows npc>0 share",(ev.npc>0).mean(),"click rate",ev[ev.npc>0].clk.mean(),"vs",ev[ev.npc==0].clk.mean())
print("clicked npc>0:",len(g),"hit",g.hit.mean(),"onslate",g.onslate.mean(),"hit|on",g[g.onslate].hit.mean())
print(pd.crosstab([g.ci_pastclick,g.ci_seen],g.ci_inround,normalize="all").round(3))
print("non-hit clicked breakdown:"); nh=g[~g.hit]
print(pd.crosstab([nh.ci_pastclick,nh.ci_seen],[nh.onslate,nh.ci_inround],normalize="all").round(3))
print(g.groupby("day").agg(n=("hit","size"),hit=("hit","mean"),on=("onslate","mean"),pc=("ci_pastclick","mean"),inr=("ci_inround","mean")).round(3))
print(g.groupby("k").agg(n=("hit","size"),hit=("hit","mean"),on=("onslate","mean"),pc=("ci_pastclick","mean"),inr=("ci_inround","mean")).round(3))
print(g.groupby(g.npc.clip(upper=6)).agg(n=("hit","size"),hit=("hit","mean"),on=("onslate","mean"),pc=("ci_pastclick","mean")).round(3))
print(ev[ev.npc>0].groupby("n").agg(rows=("clk","size"),clk=("clk","mean"),on=("onslate","mean")).round(3))
ev.to_parquet("ev2.parquet"); c.to_parquet("c2.parquet")
