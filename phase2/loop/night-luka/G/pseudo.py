import pandas as pd, numpy as np, hashlib, sys
B="C:/Users/luka/Documents/Huawei/"
lab=pd.read_csv(B+"phase-2-round-2-labels.csv"); cat=pd.read_csv(B+"phase-2-round-2-input/catalog.csv")
for c in ("event_id","user_id","itemID"): lab[c]=lab[c].astype(str)
T0=1736812800
lab=lab.sort_values(["user_id","timestamp"],kind="stable")
lab["ei"]=lab.groupby("user_id").event_id.transform(lambda s: pd.factorize(s)[0])
def build(cut,end):
    h=lab[lab.timestamp<cut].copy(); te=lab[(lab.timestamp>=cut)&(lab.timestamp<end)]
    h["eic"]=np.where(h.clicked==1,h.ei,-1); h["tc"]=np.where(h.clicked==1,h.timestamp,0)
    h["cr"]=h.clicked*(h.timestamp>=T0); h["sr"]=(h.timestamp>=T0).astype(int)
    h["c1"]=h.clicked*((h.timestamp>=T0-432000)&(h.timestamp<T0)); h["s1"]=((h.timestamp>=T0-432000)&(h.timestamp<T0)).astype(int)
    ui=h.groupby(["user_id","itemID"]).agg(c=("clicked","sum"),s=("clicked","size"),eilc=("eic","max"),tlc=("tc","max"),tls=("timestamp","max"),cr=("cr","sum"),sr=("sr","sum"),c1=("c1","sum"),s1=("s1","sum")).reset_index()
    hh=h.merge(ui[["user_id","itemID","eilc"]],on=["user_id","itemID"])
    ssl=hh[hh.ei>hh.eilc].groupby(["user_id","itemID"]).size().rename("ssl")
    ui=ui.join(ssl,on=["user_id","itemID"]); ui["ssl"]=ui.ssl.fillna(0)
    ui=ui.join(h.groupby("user_id").agg(ne=("ei","max")),on="user_id")
    ui=ui.merge(cat,on="itemID",how="left")
    ev=te.groupby("event_id").agg(user_id=("user_id","first"),t=("timestamp","first"),n=("itemID","size"),clk=("clicked","max")).reset_index().rename(columns={"event_id":"rowid"})
    ck=te[te.clicked==1][["event_id","itemID"]].rename(columns={"itemID":"ci","event_id":"rowid"})
    ev=ev.merge(ck,on="rowid",how="left").sort_values(["user_id","t"]); ev["k"]=ev.groupby("user_id").cumcount(); ev["hrs"]=(ev.t-cut)/3600
    ev["half"]=ev.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
    cand=ev.merge(ui[ui.c>0],on="user_id")
    cand=cand[(cand.valid_from<=cand.t)&(cand.t<cand.valid_to)].copy()
    sl=te[["event_id","itemID"]].rename(columns={"event_id":"rowid"}).assign(onslate=1)
    cand=cand.merge(sl,on=["rowid","itemID"],how="left"); cand["onslate"]=cand.onslate.fillna(0)
    cand["y"]=(cand.itemID==cand.ci).astype(int); cand["miss"]=cand.s-cand.c
    return cand,ev
if __name__=="__main__":
    for d in (0,1,2,2.5,3):
        cand,ev=build(T0+int(d*86400),T0+432000)
        cand.to_parquet(f"ps_{d}.parquet"); ev.to_parquet(f"psev_{d}.parquet"); print(d,len(cand),len(ev))
