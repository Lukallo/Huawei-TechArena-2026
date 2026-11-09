import numpy as np
from softmax_ft import finetune
import base_sweep as BS
X, P, T, c = BS.X, BS.P, BS.T, BS.c
rng = np.random.default_rng(0)
# pseudo-events from the click log before c: target = a click, query = up to 20 previous clicks of that user
o = np.lexsort((X.lt, X.lu)); u_s, i_s = X.lu[o], X.li[o]
start = np.r_[0, np.flatnonzero(np.diff(u_s)) + 1]; pos = np.arange(len(u_s)) - np.repeat(start, np.diff(np.r_[start, len(u_s)]))
keep = np.where(pos >= 3)[0]                       # need some history for the query
keep = rng.choice(keep, min(len(keep), 600_000), replace=False)
H = np.full((len(keep), 20), -1, np.int32)
for j in range(1, 21):
    src = keep - j; ok = pos[keep] >= j
    H[ok, 20 - j] = i_s[src[ok]]
pop = np.bincount(X.li, minlength=P.NI).astype(float); pop /= pop.sum()
neg = rng.choice(P.NI, size=(len(keep), 9), p=pop)  # popularity-sampled stand-ins for the unseen slate
cand = np.concatenate([i_s[keep][:, None], neg], 1).astype(np.int32)
cpos = np.zeros(len(keep), np.int64)
print(f"pseudo-events: {len(keep):,}  real events: {len(BS.tr):,}", flush=True)
Vn = X.embed(14, 0.4, 0.35)
real = (BS.items_by_ev[BS.tr], BS.y_by_ev[BS.tr].argmax(1), BS.allH[BS.tr].astype(np.int32))
V, _ = finetune(Vn, *real, epochs=8, log=lambda *a: None)
print(f"real events only:            sphere-8 within-AUC {BS.sph_auc(V):.4f}", flush=True)
for frac in (0.5, 1.0):
    n = int(len(keep) * frac)
    C = np.concatenate([real[0], cand[:n]]); Pp = np.concatenate([real[1], cpos[:n]]); Hh = np.concatenate([real[2], H[:n]])
    V, _ = finetune(Vn, C, Pp, Hh, epochs=8, log=lambda *a: None)
    print(f"real + {n:,} pseudo-events: sphere-8 within-AUC {BS.sph_auc(V):.4f}", flush=True)
