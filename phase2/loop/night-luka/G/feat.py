import pandas as pd, numpy as np, sys, hashlib
B="C:/Users/luka/Documents/Huawei/"
def build(r):
    inp=f"{B}phase-2-round-{r}-input/"
    h=pd.read_parquet(inp+"feedback_long.parquet"); x=pd.read_csv(inp+"x_pred.csv"); cat=pd.read_csv(inp+"catalog.csv")
    for c in ("event_id","user_id","itemID"): h[c]=h[c].astype(str)
    lab=pd.read_parquet(f"lab{r}.parquet")
    t0=x.timestamp.min()
    h=h.sort_values(["user_id","timestamp"],kind="stable")
    e=h.groupby("event_id").agg(n=("itemID","size"),anyc=("clicked","max"))
    h=h.join(e,on="event_id")
    h["cn"]=h.clicked*np.log(h.n.clip(lower=1)+1)      # click weighted by slate size
    h["lost"]=((h.clicked==0)&(h.anyc==1)).astype(int)
    h["r1"]=(h.n>3)|(h.timestamp>=1736380800)
    h["c_new"]=h.clicked*(h.timestamp>=1736380800); h["c_old"]=h.clicked*(h.timestamp<1736380800)
    h["s_new"]=(h.timestamp>=1736380800).astype(int)
    h["tc"]=np.where(h.clicked==1,h.timestamp,0)
    # per-user event index
    h["ei"]=h.groupby("user_id").event_id.transform(lambda s: pd.factorize(s)[0])
    h["eic"]=np.where(h.clicked==1,h.ei,-1)
    h["c_solo"]=h.clicked*(h.n==1)
    h["inv_n"]=(1-h.clicked)/h.n
    ui=h.groupby(["user_id","itemID"]).agg(c=("clicked","sum"),s=("clicked","size"),cn=("cn","sum"),lost=("lost","sum"),c_new=("c_new","sum"),c_old=("c_old","sum"),s_new=("s_new","sum"),
        tlc=("tc","max"),tls=("timestamp","max"),tfs=("timestamp","min"),eilc=("eic","max"),eils=("ei","max"),c_solo=("c_solo","sum"),missw=("inv_n","sum")).reset_index()
    ue=h.groupby("user_id").agg(ne=("ei","max"),uc=("clicked","sum"),tlast=("timestamp","max"))
    ui=ui.join(ue,on="user_id")
    # shows since last click
    hh=h.merge(ui[["user_id","itemID","eilc"]],on=["user_id","itemID"])
    ssl=hh[hh.ei>hh.eilc].groupby(["user_id","itemID"]).size().rename("ssl")
    ui=ui.join(ssl,on=["user_id","itemID"]); ui["ssl"]=ui.ssl.fillna(0)
    ui=ui.merge(cat,on="itemID",how="left")
    ev=lab.groupby("rowid").agg(user_id=("user_id","first"),t=("timestamp","first"),n=("itemID","size"),clk=("clicked","max")).reset_index()
    ck=lab[lab.clicked==1][["rowid","itemID"]].rename(columns={"itemID":"ci"})
    ev=ev.merge(ck,on="rowid",how="left")
    ev=ev.sort_values(["user_id","t"]); ev["k"]=ev.groupby("user_id").cumcount(); ev["hrs"]=(ev.t-t0)/3600
    ev["half"]=ev.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
    cand=ev[["rowid","user_id","t","k","hrs"]].merge(ui[ui.c>0],on="user_id")
    cand=cand[(cand.valid_from<=cand.t)&(cand.t<cand.valid_to)].copy()
    sl=lab[["rowid","itemID"]].assign(onslate=1)
    cand=cand.merge(sl,on=["rowid","itemID"],how="left"); cand["onslate"]=cand.onslate.fillna(0)
    cand=cand.merge(ev[["rowid","ci","clk","n","half"]],on="rowid")
    cand["y"]=(cand.itemID==cand.ci).astype(int)
    cand.to_parquet(f"cand{r}.parquet"); ev.to_parquet(f"ev{r}.parquet"); ui.to_parquet(f"ui{r}.parquet")
    print(r,len(cand),cand.rowid.nunique())
for r in (1,2): build(r)
