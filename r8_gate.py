"""R8 grid gate, run unattended by logs_r6/r8_watch.sh. Gates a val column over a base val blend (pool va_rowidx order).
  python r8_gate.py NAME COL_VA.npy [mode=family|rider] [BASE=data/r8/box2_PROBE_P5_va.npy]
family: rank-blend (1-w)*rank(base) + w*rank(col); rider: probit(rank(base)) + w*z(col). w by grid on training folds,
4 random event folds x 2 seeds. Prints one line and appends it to logs_r6/CANDIDATES.txt."""
import sys, time, numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score
name, colf = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "family"
basef = sys.argv[4] if len(sys.argv) > 4 else "data/r8/box2_PROBE_P5_va.npy"
z = np.load("data/r8/pool_r6_rg.npz"); y = z["y_va"]; ridx = z["va_rowidx"]
b = np.load(basef).astype(float); c = np.load(colf).astype(float)
assert len(b) == len(y) == len(c), (len(b), len(y), len(c))
c = np.nan_to_num(c, nan=np.nanmean(c))
ev = np.load("data/train.npz")["r_ev"][ridx]
if mode == "family":
    rb, rc = rankdata(b) / len(b), rankdata(c) / len(c); W = np.linspace(0, 0.6, 31); s = lambda w, m: (1 - w) * rb[m] + w * rc[m]
else:
    pb = norm.ppf((rankdata(b) - .5) / len(b)); zc = (c - c.mean()) / c.std(); W = np.linspace(-0.15, 0.15, 61); s = lambda w, m: pb[m] + w * zc[m]
ue = np.unique(ev); d = []; ws = []
for seed in (7, 11):
    f = np.random.default_rng(seed).integers(0, 4, len(ue))[np.searchsorted(ue, ev)]
    for k in range(4):
        tr, te = f != k, f == k
        w = W[int(np.argmax([roc_auc_score(y[tr], s(w, tr)) for w in W]))]; ws.append(w)
        d.append(roc_auc_score(y[te], s(w, te)) - roc_auc_score(y[te], s(0.0, te)))
d = np.array(d); line = (f"{time.strftime('%m-%d %H:%M')} R8 gate {name} ({mode}, base {basef.split('/')[-1]}): "
       f"{d.mean():+.6f} pos {int((d > 0).sum())}/8 w~{np.median(ws):.3f} | standalone AUC {roc_auc_score(y, c):.5f}")
print(line); open("logs_r6/CANDIDATES.txt", "a").write(line + "\n")
