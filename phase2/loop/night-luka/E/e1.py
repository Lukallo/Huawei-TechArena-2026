# proxy for "on slate only because we offered it": round 2
import pandas as pd, numpy as np
R="C:/ta/night-luka/phase2/loop/night-luka/R/"; V="C:/Users/luka/Documents/Huawei/wt_data2/venue_data/round-2/"
ev=pd.read_pickle(R+"rows.pkl").drop_duplicates("rowid"); lab=pd.read_pickle(R+"lab.pkl")
picks={k:pd.read_csv(V+f"r2_ours_submitted_model_{k}.csv").set_index("rowid").itemID for k in ("r2ad","r2alt","r2m4","r2riv")}
for k,s in picks.items(): ev[k]=ev.rowid.map(s)
slate=set(zip(lab.event_id,lab.itemID))
ev["day"]=(ev.hr//24).astype(int); ev["hb"]=ev.hr.astype(int)
lab2=lab.merge(ev[["event_id","r2ad","hb","day"]],on="event_id")
lab2["ours"]=lab2.itemID==lab2.r2ad
oth=lab2[~lab2.ours]   # slate appearances not explained by our offer
n_round=oth.groupby("itemID").size(); n_day=oth.groupby(["itemID","day"]).size(); n_hr=oth.groupby(["itemID","hb"]).size()
ev["on_ad"]=[(e,i) in slate for e,i in zip(ev.event_id,ev.r2ad)]
ev["oth_round"]=ev.r2ad.map(n_round).fillna(0); ev["oth_day"]=pd.Series(list(zip(ev.r2ad,ev.day))).map(n_day).fillna(0).values
ev["oth_hr"]=pd.Series(list(zip(ev.r2ad,ev.hb))).map(n_hr).fillna(0).values
# our offer count per item
ev["our_n"]=ev.r2ad.map(ev.r2ad.value_counts())
print("r2ad on slate",ev.on_ad.mean().round(4))
# validation: unsubmitted alternatives' picks that differ from r2ad -> were they on slate? (rival offered) by rarity bucket of item in other slates
for k in ("r2alt","r2m4","r2riv"):
    d=ev[ev[k]!=ev.r2ad].copy(); d["on"]=[(e,i) in slate for e,i in zip(d.event_id,d[k])]
    d["oth_round"]=d[k].map(n_round).fillna(0); d["oth_hr"]=pd.Series(list(zip(d[k],d.hb))).map(n_hr).fillna(0).values
    # exclude own row: oth counts include this row if on slate
    d["oth_round_x"]=d.oth_round-d.on; d["oth_hr_x"]=d.oth_hr-d.on
    print(f"--{k}: differing rows {len(d)} on-slate {d.on.mean():.3f}")
    print("  by other-slate count of item in round (excl this row):",d.groupby(pd.cut(d.oth_round_x,[-1,0,2,10,50,200,1e9]),observed=True).on.agg(["mean","size"]).round(3).to_dict("index"))
    print("  by same-hour other-slate count:",d.groupby(pd.cut(d.oth_hr_x,[-1,0,1,3,1e9]),observed=True).on.agg(["mean","size"]).round(3).to_dict("index"))
# r2ad distribution by proxies
print("r2ad rows by oth_round:",pd.cut(ev.oth_round,[-1,0,2,10,50,200,1e9]).value_counts().sort_index().to_dict())
print("r2ad rows by oth_hr==0:",(ev.oth_hr==0).sum(),"oth_day==0:",(ev.oth_day==0).sum())
# slate size check: rows where our pick is exclusive should have larger slates?
for nm,m in (("round-exclusive",ev.oth_round==0),("hour-exclusive",ev.oth_hr==0),("common",ev.oth_round>50)):
    print(nm, "rows",m.sum(),"clicked",ev[m].clicked.sum(),"slate n",ev[m].n.mean().round(2),"our pick clicked|clicked",(ev[m&(ev.clicked==1)].ci==ev[m&(ev.clicked==1)].r2ad).mean().round(3),"known",ev[m].known.mean().round(2))
print("overall slate n",ev.n.mean().round(2))
ev.to_pickle("ev2.pkl")
