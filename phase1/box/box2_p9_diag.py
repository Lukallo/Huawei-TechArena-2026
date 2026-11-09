#!/usr/bin/env python3
"""box2 P9 diagnosis (Marsellus 08:00: P9 public -0.000039 vs P5; P6 -0.000016; both carry within-slate taste pieces).
(1) val: AUC of P5 -> P7 -> P9 and each step's delta split EXACTLY into within-event and between-event pairs.
(2) val vs eval, label-free, for the two added pieces D7 = P7 offsets - P5 offsets and DL = 0.4 L1:
    sd, between-event share of variance, corr with the P5 offset column, within-slate sd, and per-eval-day mean / sd drift.
    A piece whose eval behaviour differs from val is the transfer suspect. (box2 can only reach P5's offsets, not its member blend,
    on the eval side, so (2) compares the offset pieces themselves.)"""
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
C = "/home/dcvetkovic/work/perftest/combo_in"; W = "box/work/gridE"
L = lambda p: np.load(p).astype(np.float64).ravel()
y = np.load(f"{W}/base.npz")["y"].astype(int); N = len(y); E = N // 10
P5, P7, P9 = L(f"{C}/box2_PROBE_P5_va.npy"), L(f"{C}/box2_PROBE_P7_va.npy"), L(f"{C}/box2_PROBE_P9_va.npy")


def split(a, b):
    """global delta AUC(b) - AUC(a) split into within-event and between-event pair contributions (exact pair counts)."""
    Y = y.reshape(E, 10); npos, nneg = Y.sum(1), 10 - Y.sum(1)
    def counts(s):
        S = s.reshape(E, 10); gt = (S[:, :, None] > S[:, None, :]) + 0.5 * (S[:, :, None] == S[:, None, :])
        return (gt * Y[:, :, None] * (1 - Y)[:, None, :]).sum()
    Wp = (npos * nneg).sum(); Gp = y.sum() * (N - y.sum())
    dw = (counts(b) - counts(a)) / Gp                                     # within-event pairs' share of the global delta
    dg = AUC(y, b) - AUC(y, a)
    return dg, dw, dg - dw, Wp / Gp


print(f"val AUC: P5 {AUC(y, P5):.5f}  P7 {AUC(y, P7):.5f}  P9 {AUC(y, P9):.5f}")
for nm, a, b in (("P7 - P5", P5, P7), ("P9 - P7", P7, P9), ("P9 - P5", P5, P9)):
    dg, dw, db, wp = split(a, b)
    print(f"  {nm}: global {dg:+.6f} = within {dw:+.6f} + between {db:+.6f}  (within pairs are {wp:.4%} of all pairs)")

# ---- label-free val vs eval behaviour of the added offset pieces
offP5 = {s: 0.07 * L(f"{C}/fm_f24_{s}.npy") + 0.02 * L(f"box/work/r102/r102_{s}.npy") + 0.147 * L(f"box/work/r95m_{s}.npy")
         + 0.059 * L(f"box/work/r95d_{s}.npy") + 0.034 * L(f"{C}/wolf_w6b_{s}.npy") for s in ("va", "ev")}
o7 = {"va": L(f"{C}/box3_P7_off_va.npy"), "ev": L(f"{C}/box3_P7_off_ev.npy")}
D7 = {s: o7[s] - offP5[s] for s in o7}; DL = {s: 0.4 * L(f"{C}/box4_L1_{s}.npy") for s in ("va", "ev")}
Ev = np.load("data/eval.npz"); er = Ev["r_ev"].astype(np.int64); eday = ((Ev["e_ts"] - 1737936000) // 86400)[er]
evid = {"va": np.repeat(np.arange(E), 10), "ev": er}
print("\nlabel-free piece behaviour (va | ev):")
for nm, D in (("D7 = P7 - P5 offsets", D7), ("0.4 L1", DL)):
    out = []
    for s in ("va", "ev"):
        x = D[s]; g = evid[s]; n = np.bincount(g); m = (np.bincount(g, weights=x) / n)[g]
        bsh = m.var() / x.var(); wsd = (x - m).std(); c = np.corrcoef(x, offP5[s])[0, 1]
        out.append(f"sd {x.std():.4f} between-share {bsh:.3f} within-sd {wsd:.4f} corr(P5 off) {c:+.3f}")
    print(f"  {nm}:\n     va  {out[0]}\n     ev  {out[1]}")
    md = [D["ev"][eday == d].mean() for d in range(7)]; sdd = [D["ev"][eday == d].std() for d in range(7)]
    print(f"     ev by day 0-6: mean {np.round(md, 4).tolist()} sd {np.round(sdd, 4).tolist()}")
