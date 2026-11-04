"""Shared loader. mode va|d6|ev -> CUT and target rows (user,item,tb,dt,ts,ev-id, history access).
va: pool va_rowidx order (train.npz rows). d6: box5_d6_rows order. ev: pool ev_rowid order (eval.npz rows)."""
import numpy as np
R="C:/Users/Adarsh Arun/Downloads/Huawei-TechArena-2026/"
NU,NI=54456,50000
CUTS={"va":1737676800,"d6":1737849600,"ev":1737936000}
def load(mode):
    T=np.load(R+"data/train.npz"); D={k:T[k] for k in T.keys()}
    D["rts"]=D["e_ts"][D["r_ev"]]; D["y"]=D["r_click"].astype(np.float64)
    cut=CUTS[mode]; D["cut"]=cut; D["pre"]=D["rts"]<cut
    if mode=="ev":
        E=np.load(R+"data/eval.npz"); P=np.load(R+"data/r8/pool_r6_rg.npz")
        ix={r:i for i,r in enumerate(E["r_rowid"].astype(str))}
        perm=np.array([ix[r] for r in P["ev_rowid"].astype(str)]); assert len(np.unique(perm))==len(perm)==len(E["r_rowid"])
        S=dict(src=E,rows=perm)
    else:
        rows=np.load(R+"data/r8/pool_r6_rg.npz")["va_rowidx"] if mode=="va" else np.load(R+"data/r8/d6/box5_d6_rows.npy")
        rows=rows.astype(np.int64); S=dict(src=T,rows=rows)
        assert (D["rts"][rows]>=cut).all()
    src,rows=S["src"],S["rows"]; e=src["r_ev"][rows]
    tg=dict(u=src["r_user"][rows],i=src["r_item"][rows],ev=e,ts=src["e_ts"][e],tb=src["e_tb"][e],dt=src["e_dt"][e],
            h_off=src["h_off"],h_item=src["h_item"],h_ts=src["h_ts"])
    return D,tg
