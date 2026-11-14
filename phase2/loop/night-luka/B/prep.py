# Area B prep: per x_pred row frame for round r with label outcome, slate, new/thin flags, consensus ranking, missdecay pick.
# Usage: prep.py r  -> B/rows_r{r}.pkl
import sys, numpy as np, pandas as pd
r=int(sys.argv[1]); B="C:/Users/luka/Documents/Huawei/"; OUT="C:/ta/night-luka/phase2/loop/night-luka/B/"
WIN={1:(1736380800,1736812800),2:(1736812800,1737244800)}
fb=pd.read_parquet(B+f"phase-2-round-{r}-input/feedback_long.parquet")
x=pd.read_parquet(B+f"phase-2-round-{r}-input/x_pred.parquet")
cat=pd.read_parquet(B+f"phase-2-round-{r}-input/catalog.parquet").set_index("itemID")
lab=pd.read_csv(B+f"phase-2-round-{r}-labels.csv"); lo,hi=WIN[r]; lab=lab[(lab.timestamp>=lo)&(lab.timestamp<hi)]
# label events -> slate + clicked
g=lab.groupby("event_id"); ev=g.agg(user_id=("user_id","first"),timestamp=("timestamp","first"),clk=("clicked","max")).reset_index()
sl=g.itemID.apply(frozenset).rename("slate"); ev=ev.merge(sl,left_on="event_id",right_index=True)
ci=lab[lab.clicked==1].groupby("event_id").itemID.first().rename("ci"); ev=ev.merge(ci,left_on="event_id",right_index=True,how="left")
x=x.merge(ev[["user_id","timestamp","clk","slate","ci"]],on=["user_id","timestamp"],how="left")
print("rows",len(x),"matched",x.slate.notna().sum(),"clicked",(x.clk==1).sum())
x=x.sort_values(["user_id","timestamp"]).reset_index(drop=True)
x["k"]=x.groupby("user_id").cumcount()
# history per user
fe=fb.groupby("event_id").agg(user_id=("user_id","first"),t=("timestamp","first"),c=("clicked","max")).reset_index()
nev=fe.groupby("user_id").size(); ncl=fe.groupby("user_id").c.sum()
x["nev"]=x.user_id.map(nev).fillna(0).astype(int); x["ncl"]=x.user_id.map(ncl).fillna(0).astype(int); x["new"]=x.nev==0
# consensus ranking: clicks in last 5 days
tmax=fb.timestamp.max(); fc=fb[(fb.clicked==1)&(fb.timestamp>=tmax-5*86400)]
pc=fc.itemID.value_counts(); rank=list(pc.index[:50])
vf=cat.valid_from.to_dict(); vt=cat.valid_to.to_dict()
def valid(i,t): return i in vf and vf[i]<=t<vt[i]
def topk(t,K=5):
    o=[]
    for i in rank:
        if valid(i,t): o.append(i)
        if len(o)==K: break
    return o+[None]*(K-len(o))
T=x.timestamp.to_numpy(); tops=[topk(t) for t in T]
for j in range(5): x[f"c{j+1}"]=[a[j] for a in tops]
print("consensus top5", [(i[-8:],int(pc[i]),int(vt[i])) for i in rank[:6]])
# missdecay pick (python re-impl of solution r3 rule, m=d=0.1); None if no valid past click
E={}
for u,grp in fb.sort_values("timestamp").groupby("user_id",sort=False):
    evs=[]
    for eid,ge in grp.groupby("event_id",sort=False):
        ds=list(dict.fromkeys(ge.itemID.tolist())); cc=ge.itemID[ge.clicked==1]
        evs.append((int(ge.timestamp.iloc[0]),ds,cc.iloc[0] if len(cc) else None))
    evs.sort(key=lambda e:e[0]); E[u]=evs
md=[None]*len(x)
for u,R in x.groupby("user_id").groups.items():
    evs=E.get(u)
    if not evs: continue
    cnt,shw,lastc,since={}, {}, {}, {}
    for j,(tt,ds,cc) in enumerate(evs):
        for i in ds:
            shw[i]=shw.get(i,0)+1
            if i in lastc and i!=cc: since[i]=since.get(i,0)+1
        if cc is not None: cnt[cc]=cnt.get(cc,0)+1; lastc[cc]=j; since[cc]=0
    for ri in R:
        t=T[ri]; best,bs=None,None
        for i,c in cnt.items():
            if not valid(i,t): continue
            num=c-0.1*(shw.get(i,c)-c); sc=((num/(1+0.1*since.get(i,0))) if num>0 else num, lastc[i])
            if bs is None or sc>bs: best,bs=i,sc
        md[ri]=best
x["md"]=md
x["day"]=(x.timestamp-lo)//86400; x["hour"]=(x.timestamp%86400)//3600
f=x.groupby("user_id").timestamp.agg(["min","max"]); x["fday"]=x.user_id.map((f["min"]-lo)//86400); x["fhour"]=x.user_id.map((f["min"]%86400)//3600)
x["span"]=x.user_id.map((f["max"]-f["min"])/86400)
x.to_pickle(OUT+f"rows_r{r}.pkl"); print("new rows",x.new.sum(),"thin(1-3 ev) rows",((x.nev>=1)&(x.nev<=3)).sum(),"md none among known",(x.md.isna()&~x.new).sum())
