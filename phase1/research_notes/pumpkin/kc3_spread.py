# Does the dispersion of a user's first-k clicked vectors (FINN amortised variance) predict how reliable their direction is?
import sys, numpy as np
D = sys.argv[1]; V = np.load(f"{D}/sphfit_c1737936000_k24_r172.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets = T["e_ts"]
cu, ci, ct = ru[rc], ri[rc], ets[rev[rc]]; o = np.lexsort((ct, cu)); cu, ci = cu[o], ci[o]
starts = np.r_[0, np.flatnonzero(np.diff(cu)) + 1]; ends = np.r_[starts[1:], len(cu)]
for k in (2, 3, 4):
    sp, cs = [], []
    for s, e in zip(starts, ends):
        if e - s < k + 3: continue
        f = V[ci[s:s + k]]; m = f.mean(0); fut = V[ci[s + k:e]].mean(0)
        sp.append(1 - (m @ m)); cs.append(m @ fut / (np.linalg.norm(m) * np.linalg.norm(fut) + 1e-12))
    sp, cs = np.array(sp), np.array(cs); q = np.quantile(sp, [0.25, 0.5, 0.75])
    bins = np.digitize(sp, q)
    print(f"k={k}: n={len(sp):,}  corr(spread, future cosine) = {np.corrcoef(sp, cs)[0,1]:+.3f};  mean future cosine by spread quartile (tight→dispersed): " + " ".join(f"{cs[bins==b].mean():.3f}" for b in range(4)))
