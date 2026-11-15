import pandas as pd, numpy as np
ev = pd.read_pickle("ev3.pkl")
c = ev[ev.clicked==1].reset_index(drop=True)
def load(f):
    return c.rowid.map(pd.read_csv(f).set_index("rowid").itemID)
base = load("p_151.csv")
def paired(pick, mask=None, ref=None, B=300, seed=0, label="", quiet=False):
    """paired diff (pick - ref) in points over ALL clicked rows (official-ish scale: realised and IPW), user bootstrap SE, halves"""
    ref = base if ref is None else ref
    d = ((pick==c.ci).astype(float) - (ref==c.ci).astype(float)).to_numpy()
    if mask is not None: d = d*np.asarray(mask, float)
    out={}
    for nm, w in (("real", np.ones(len(c))), ("ipw", c.w.to_numpy())):
        for hf in ("all",0,1):
            sel = np.ones(len(c),bool) if hf=="all" else (c.half==hf).to_numpy()
            g = pd.DataFrame({"u":c.user_id[sel], "dw":(d*w)[sel], "w":w[sel]}).groupby("u").sum()
            dw=g.dw.to_numpy(); ww=g.w.to_numpy()
            est = dw.sum()/ww.sum()*100
            idx = np.random.default_rng(seed).integers(0,len(g),(B,len(g)))
            se = (dw[idx].sum(1)/ww[idx].sum(1)*100).std()
            out[(nm,hf)]=(est,se)
    if not quiet:
        print(f"{label:34s} " + " | ".join(f"{nm}:{hf} {out[(nm,hf)][0]:+.2f} ({out[(nm,hf)][1]:.2f})" for nm in ("real","ipw") for hf in ("all",0,1)) + f" | rows changed {(pick!=ref).sum()}")
    return out
