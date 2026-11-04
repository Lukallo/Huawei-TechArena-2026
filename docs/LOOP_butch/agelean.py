"""Per P5 member: within-slate corr with item log-age (box1 gridA def), val (C4) vs eval (C7)."""
import sys; sys.path.insert(0, "/root/w/s")
import numpy as np, pandas as pd, json
from scipy.stats import rankdata
T = np.load("/root/w/dl/data_npz/data/train.npz"); Ev = np.load("/root/w/dl/data_npz/data/eval.npz")
Z = np.load("/root/w/repo/adx/pool_rg/pool_r6_rg.npz"); W = json.load(open("/root/w/repo/adx/pool_rg/pool_r6_rg.json"))["weights"]
vri, erid = Z["va_rowidx"], Z["ev_rowid"]
ets, r_ev, r_i = T["e_ts"], T["r_ev"], T["r_item"]; rt = ets[r_ev]; NI = int(max(r_i.max(), Ev["r_item"].max())) + 1
def age(cut, items, te):
    pre = rt < cut; first = np.full(NI, np.iinfo(np.int64).max); np.minimum.at(first, r_i[pre], rt[pre])
    return np.where(first[items] < te, np.log1p((te - first[items]) / 3600), 0.0)
C4, C7 = 1737676800, 1737936000
a_va = age(C4, r_i[vri], ets[r_ev[vri]])
pos = pd.Series(np.arange(len(Ev["r_rowid"])), index=Ev["r_rowid"]).loc[erid].values   # pool ev order -> eval.npz rows
a_ev = age(C7, Ev["r_item"][pos], Ev["e_ts"][Ev["r_ev"][pos]])
ev_va, ev_ev = r_ev[vri], Ev["r_ev"][pos]
def within(x, e):
    s = pd.Series(x); return (s - s.groupby(e).transform("mean")).values
wa_va, wa_ev = within(a_va, ev_va), within(a_ev, ev_ev)
print(f"mean within-slate sd of log age: val {pd.Series(a_va).groupby(ev_va).std(ddof=0).mean():.4f}  eval {pd.Series(a_ev).groupby(ev_ev).std(ddof=0).mean():.4f}  (vincent: 0.0225 / 0.0132)")
plan = pd.read_csv("/root/w/mem/plan.tsv", sep="\t", header=None, names=["fam", "field", "md5", "file"]); kept = json.load(open("/root/w/dl/c14a/kept.json"))
cols = {k: (Z[f"va_{k}"], Z[f"ev_{k}"]) for k in W}
for f in kept:
    p = plan[plan.fam == f["name"]].set_index("field")["file"]; L = lambda k: np.load("/root/w/mem/" + p[k]).ravel()
    v, r = L("val"), L("val_rows"); va = v[pd.Series(np.arange(len(r)), index=r).reindex(vri).values.astype(int)]
    e, er = L("ev"), L("ev_rows"); rid = Ev["r_rowid"][er]; evs = pd.Series(e, index=rid).loc[erid].values
    cols[f["name"]] = (va, evs)
w = {"tsfx24g": 0.6875, "mnlx_tsf_k16_seed0": 0.0625, "mnlx_tsf_k20_seed0": 0.5, "mnlx_warm_k12_seed0": 1.0625, "tsfxw14g": 0.4375, "tsfx20g": 1.375, "tsfx16g": 1.5625, "rglgb": 0.125, "mg_l1b": 0.0625, "box5_r18_k20g6": 1.0625, "mg_l14_b0": 0.0625, "l15_l1xm": 0.5625, "l15_l14xm": 0.5, "rggen": 2.3125, "box2_l15_l14hg6": 2.5625, "box2_j18g6x": 3.5, "box3_i2c_r18gb1_g6s4": 2.6875, "box4_mnlx_g6s23s4": 0.1875, "box6_mnlx_g6k20s23": 0.125, "box5_mnlx_g6s01_k16": 0.125, "rgxg6": 5.5625, "box6_j26k24r18gs4": 5.875, "box5_r18j40dk16s4": 12.5625, "box6_r84s4": 4.4375}
rows = []
for k, (va, evs) in cols.items():
    zv, ze = rankdata(va) / len(va), rankdata(evs) / len(evs)        # gate.py rank-normalisation, per side
    wv, we = within(zv, ev_va), within(ze, ev_ev)
    cv, ce = np.corrcoef(wv, wa_va)[0, 1], np.corrcoef(we, wa_ev)[0, 1]
    bv, be = (wv @ wa_va) / (wa_va @ wa_va), (we @ wa_ev) / (wa_ev @ wa_ev)   # slope per unit log-age
    rows.append((k, w.get(k, 0) / 48, cv, ce, ce - cv, bv, be))
df = pd.DataFrame(rows, columns=["member", "P5_weight", "corr_va", "corr_ev", "corr_gap", "slope_va", "slope_ev"]).sort_values("P5_weight", ascending=False)
pd.set_option("display.width", 200); print(df.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
wsum = df.P5_weight.sum(); print(f"P5-weighted mean corr: va {(df.P5_weight * df.corr_va).sum() / wsum:+.4f}  ev {(df.P5_weight * df.corr_ev).sum() / wsum:+.4f}")
df.to_csv("/root/w/agelean.tsv", sep="\t", index=False, float_format="%.5f")
np.save("/root/w/age_within_va.npy", wa_va); np.save("/root/w/age_within_ev.npy", wa_ev)
