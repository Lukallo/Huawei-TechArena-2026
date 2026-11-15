import pandas as pd, numpy as np, glob, hashlib
B="C:/Users/luka/Documents/Huawei/"
def load(r):
    lab=pd.read_csv(B+f"phase-2-round-{r}-labels.csv",dtype={"timestamp":np.int64})
    x=pd.read_csv(B+f"phase-2-round-{r}-input/x_pred.csv",dtype={"timestamp":np.int64})
    l=lab.merge(x,on=["user_id","timestamp"])
    return lab,x,l
for r in (1,2):
    lab,x,l=load(r)
    print("round",r,"lab rows",len(lab),"events",lab.event_id.nunique(),"in xpred rows",l.rowid.nunique(),"events",l.event_id.nunique(), "tmin/max lab",lab.timestamp.min(),lab.timestamp.max(),"x",x.timestamp.min(),x.timestamp.max())
    g=l.groupby("rowid")
    ev=g.agg(k=("itemID","size"),ku=("itemID","nunique"),c=("clicked","sum"),user_id=("user_id","first"),ts=("timestamp","first"))
    print(" slate size dist",ev.k.value_counts().sort_index().to_dict()," dup items",(ev.k!=ev.ku).sum()," click rate",ev.c.mean(), "clicks>1",(ev.c>1).sum())
    print(" click rate by size",ev.groupby("k").c.mean().round(3).to_dict())
    ck=l[l.clicked==1].set_index("rowid").itemID
    slates=l.groupby("rowid").itemID.apply(set)
    for f in sorted(glob.glob(B+f"wt_data2/venue_data/round-{r}/r{r}_ours*.csv")):
        p=pd.read_csv(f).set_index("rowid").itemID.reindex(ev.index)
        on=np.array([p[i] in slates[i] for i in ev.index])
        hit=(p==ck.reindex(ev.index)).to_numpy()
        cl=ev.c.to_numpy()>0; k=ev.k.to_numpy()
        print(" ",f.split("_ours_")[-1], "on-slate %.2f"%(on.mean()*100),"hit/clicked %.2f"%(hit[cl].mean()*100),"hit/all %.2f"%(hit.mean()*100),
              "hit/clicked&on %.2f"%(hit[cl&on].mean()*100),"mean on/k %.2f"%((on/k).mean()*100),"mean on/k clicked %.2f"%((on/k)[cl].mean()*100),
              "on|clicked %.2f"%(on[cl].mean()*100),"on|noclick %.2f"%(on[~cl].mean()*100))
