"""Zed F3: share of scored candidate rows whose item has 0 pre-cut clicks (=> Vf row 0 => after centring all such items share ONE sphere direction, pipeline.py:338-342)."""
import numpy as np
D="dl/data/data/"; T=np.load(D+"train.npz"); E=np.load(D+"eval.npz"); Z=np.load("dl/box_pool.npz")
ets,rev,it,yy=T["e_ts"],T["r_ev"],T["r_item"],T["r_click"]; rts=ets[rev]
hu_ts=T["h_ts"]; h_it=T["h_item"]; NI=50000; C0=1737331200; DAY=86400
def zero_share(cut,items):
    lab=np.bincount(it[(rts<cut)&(yy>0)],minlength=NI); his=np.bincount(h_it[hu_ts<cut],minlength=NI)
    imp=np.bincount(it[rts<cut],minlength=NI)
    return (lab[items]==0).mean(), ((lab+his)[items]==0).mean(), (imp[items]==0).mean()
rows={}
rows["val pool (C4)"]=(C0+4*DAY, it[Z["va_rowidx"]])
d6=np.load("dl/box5_d6_rows.npy"); rows["d6 (C6)"]=(C0+6*DAY, it[d6])
rows["eval (C7)"]=(C0+7*DAY, E["r_item"])
for k in (1,2,3,4,5):
    m=(rts>=C0+k*DAY)&(rts<C0+(k+1)*DAY); rows[f"train frame day {k} (cut C{k})"]=(C0+k*DAY, it[m])
print("set | rows | share item with 0 labelled clicks < cut | 0 labelled+history clicks < cut | 0 impressions < cut (cold item)")
for k,(cut,items) in rows.items():
    a,b,c=zero_share(cut,items); print(f"{k:32s} {len(items):8d} | {a:.4f} | {b:.4f} | {c:.4f}")
