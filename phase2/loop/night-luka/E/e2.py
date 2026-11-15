import pandas as pd, numpy as np, sys
sys.path.insert(0,"."); from proxy import other_rows
B="C:/Users/luka/Documents/Huawei/"
ev=pd.read_pickle("ev2.pkl"); lab=pd.read_pickle("C:/ta/night-luka/phase2/loop/night-luka/R/lab.pkl")
cat=pd.read_csv(B+"phase-2-round-2-input/catalog.csv").set_index("itemID")
sl=set(zip(lab.event_id,lab.itemID))
ev["OURS"]=ev.r2ad
# validation on unsubmitted alternatives: Y != ours at this row; proxy computed from the user's OTHER rows (exclude this row)
for k in ("r2m4","r2alt","r2riv"):
    d=ev[ev[k]!=ev.OURS][["rowid","event_id","user_id","timestamp",k]].copy(); d["on"]=[(e,i) in sl for e,i in zip(d.event_id,d[k])]
    a=other_rows(ev,lab,cat,k).rename(columns={"X":k}); d=d.merge(a,on=["user_id",k],how="left").fillna({"n_cf":0,"n_cf_on":0})
    d["n_o"]=d.n_cf-1; d["n_o_on"]=d.n_cf_on-d.on   # exclude this row
    print(f"--{k} differing rows {len(d)} on-slate {d.on.mean():.3f}")
    t=d[d.n_o>=1]; print("  with >=1 other cf row:",len(t),"; P(on | absent on all other cf rows)=%.3f n=%d ; P(on | present on all other)=%.3f n=%d"%(
        t[t.n_o_on==0].on.mean(),(t.n_o_on==0).sum(),t[t.n_o_on==t.n_o].on.mean(),(t.n_o_on==t.n_o).sum()))
    for mn in (2,4):
        t2=t[(t.n_o>=mn)&(t.n_o_on==0)]; print(f"  absent on all >= {mn} other cf rows: n {len(t2)} P(on) {t2.on.mean():.3f}")
# our r2ad picks
a=other_rows(ev,lab,cat,"OURS").rename(columns={"X":"OURS"}); ev=ev.drop(columns=[c for c in ("n_cf","n_cf_on") if c in ev]).merge(a,on=["user_id","OURS"],how="left").fillna({"n_cf":0,"n_cf_on":0})
for mn in (1,2,4):
    m=(ev.n_cf>=mn)&(ev.n_cf_on==0); print(f"r2ad picks ours-only proxy (absent on all >= {mn} cf rows): rows {m.sum()} clicked {(m&(ev.clicked==1)).sum()} hit|clicked {(ev[m&(ev.clicked==1)].ci==ev[m&(ev.clicked==1)].OURS).mean():.3f}")
m=(ev.n_cf>=1)&(ev.n_cf_on==ev.n_cf); print("r2ad picks present on all cf rows (rival-offered):",m.sum(),"hit|clicked %.3f"%(ev[m&(ev.clicked==1)].ci==ev[m&(ev.clicked==1)].OURS).mean())
print("no cf rows:",(ev.n_cf==0).sum())
ev.to_pickle("ev2b.pkl")
