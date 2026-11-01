"""Discoverer round 12, part B: why did r6_b carry 0.48x and the exposure step 1.07x?
  B1 cohort mix val vs eval (delay, h_len, u_imp)
  B2 full-val and eval-mix-weighted val delta for each board step (tsn -> k24 -> r6_b)
  B3 size of the rank change on val vs on eval for each step (does the final-mode change look like the val change?)
Light: < 1 GB.
"""
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

D = "data"
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{D}/luka_v94/data/s4_Rva.npy")
keep = np.isin(mR, sR)
y = np.load(f"{D}/ovn_yva.npy")[keep]
n = len(y); E = n // 10
cols = open(f"{D}/ovn_cols.txt").read().split()
Xv = np.load(f"{D}/ovn_Xva.npy", mmap_mode="r"); Xe = np.load(f"{D}/final_Xev.npy", mmap_mode="r")
ev = np.load(f"{D}/eval.npz")["r_ev"][np.load(f"{D}/final_Rev.npy")]
assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "eval rows not grouped by event"


def coh(X, sel):
    g = lambda c: np.asarray(X[:, cols.index(c)])[sel][::10]
    d, h, u = g("hrs_since_cut"), g("h_len"), g("u_imp")
    db = np.digitize(d, [12, 24, 48, 72])
    hb = np.digitize(h, [1, 5, 20])
    ub = (u > 0).astype(int)
    return db * 8 + hb * 2 + ub, d


cv, dv = coh(Xv, keep); ce, de = coh(Xe, slice(None))
print(f"delay hours: val mean {dv.mean():.1f} q50 {np.median(dv):.1f} q90 {np.quantile(dv, .9):.1f} max {dv.max():.1f};"
      f" eval mean {de.mean():.1f} q50 {np.median(de):.1f} q90 {np.quantile(de, .9):.1f} max {de.max():.1f}")
for nm, edges in [("delay", [12, 24, 48, 72])]:
    bv = np.bincount(np.digitize(dv, edges), minlength=5) / E; be = np.bincount(np.digitize(de, edges), minlength=5) / len(de)
    print("delay bins <12,12-24,24-48,48-72,72+: val", np.round(bv, 3), "eval", np.round(be, 3))
hv = np.bincount(cv // 2 % 4, minlength=4) / E; he = np.bincount(ce // 2 % 4, minlength=4) / len(ce)
print("h_len bins 0,1-4,5-19,20: val", np.round(hv, 3), "eval", np.round(he, 3))
print("u_imp>0: val", round((cv % 2).mean(), 3), "eval", round((ce % 2).mean(), 3))
fv = np.bincount(cv, minlength=40) / E; fe = np.bincount(ce, minlength=40) / len(ce)
w_e = np.where(fv > 0, fe / np.maximum(fv, 1e-12), 0)[cv]
w = np.repeat(w_e, 10)
print(f"eval-mix weights: ESS {w_e.sum() ** 2 / (w_e ** 2).sum():.0f} of {E}")

files = {"tsn(0.827633)": ("aa/team_va.npy", "aa/team_ev.npy"),
         "k24(0.829024)": ("r5b_team_greedy_k24_va.npy", "r5b_team_greedy_k24_ev.npy"),
         "w14": ("r6_w14_va.npy", "r6_w14_ev.npy"),
         "r6_b(0.829130)": ("r6_b_va.npy", "r6_b_ev.npy")}
V = {k: np.load(f"{D}/{a}") for k, (a, b) in files.items()}
EV = {k: np.load(f"{D}/{b}") for k, (a, b) in files.items()}
for k in V:
    assert len(V[k]) == n, (k, len(V[k]))
fold = np.random.default_rng(1).integers(0, 4, E); fr = np.repeat(fold, 10)
for k in V:
    print(f"{k:16s} val {roc_auc_score(y, V[k]):.5f}  eval-mix-weighted {roc_auc_score(y, V[k], sample_weight=w):.5f}")
rk = lambda s: rankdata(s) / len(s)
steps = [("tsn(0.827633)", "k24(0.829024)", 0.001391), ("k24(0.829024)", "r6_b(0.829130)", 0.000106),
         ("k24(0.829024)", "w14", None)]
for a, b, board in steps:
    dv_ = roc_auc_score(y, V[b]) - roc_auc_score(y, V[a])
    dw = roc_auc_score(y, V[b], sample_weight=w) - roc_auc_score(y, V[a], sample_weight=w)
    # bootstrap SE over events of the plain delta
    bs = []
    rng = np.random.default_rng(2)
    for _ in range(30):
        ie = rng.integers(0, E, E); ir = (ie[:, None] * 10 + np.arange(10)).ravel()
        bs.append(roc_auc_score(y[ir], V[b][ir]) - roc_auc_score(y[ir], V[a][ir]))
    # rank change size on val vs eval (std of rank differences, and Spearman)
    sv = np.std(rk(V[b]) - rk(V[a])); se = np.std(rk(EV[b]) - rk(EV[a]))
    rv = spearmanr(V[a], V[b])[0]; re_ = spearmanr(EV[a], EV[b])[0]
    # within-event vs between-event share of the rank change
    def split(dd):
        Dd = dd.reshape(-1, 10); m = Dd.mean(1, keepdims=True)
        return ((Dd - m) ** 2).sum() / ((Dd - Dd.mean()) ** 2).sum()
    print(f"{a} -> {b}: val delta {dv_:+.5f} (boot SE {np.std(bs):.5f}), eval-mix {dw:+.5f}, board {board};"
          f" rank-diff std val {sv:.4f} eval {se:.4f} (ratio {se / sv:.2f}); spearman val {rv:.5f} eval {re_:.5f};"
          f" within-event share of rank change val {split(rk(V[b]) - rk(V[a])):.2f} eval {split(rk(EV[b]) - rk(EV[a])):.2f}")
