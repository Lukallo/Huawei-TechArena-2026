# Discoverer round 13: public(30%)/private(70%) row-split noise for OUR candidate files (val stand-in, rows of r6 _va files).
import numpy as np, os
from sklearn.metrics import roc_auc_score
D, L = "data", "data/luka_v94/data"
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{L}/s4_Rva.npy"); keep = np.isin(mR, sR)
y = np.load(f"{D}/ovn_yva.npy")[keep]
F = {t: np.load(f"{D}/{t}_va.npy") for t in ("r6_kw", "r6_k", "r6_all", "r6_w", "r6_b", "r6_w14", "r5b_team_greedy_k24")}
for t, v in F.items(): assert len(v) == len(y), (t, len(v), len(y))
print("full val:", {t: round(roc_auc_score(y, v), 5) for t, v in F.items()})
pairs = [("r6_kw", "r6_k"), ("r6_kw", "r6_all"), ("r6_kw", "r6_w"), ("r6_kw", "r6_b"), ("r6_kw", "r5b_team_greedy_k24"), ("r6_b", "r5b_team_greedy_k24")]
rng = np.random.default_rng(0); R = 100
single, dd = [], {p: [] for p in pairs}; pubd = {p: [] for p in pairs}
for _ in range(R):
    pub = rng.random(len(y)) < 0.3
    a = {t: (roc_auc_score(y[pub], v[pub]), roc_auc_score(y[~pub], v[~pub])) for t, v in F.items()}
    single.append(a["r6_kw"][0] - a["r6_kw"][1])
    for p in pairs:
        dp = a[p[0]][0] - a[p[1]][0]; dq = a[p[0]][1] - a[p[1]][1]
        dd[p].append(dp - dq); pubd[p].append(dp)
print(f"single file public-minus-private sd {np.std(single):.5f}")
for p in pairs:
    full = roc_auc_score(y, F[p[0]]) - roc_auc_score(y, F[p[1]]); pdd = np.array(pubd[p])
    print(f"{p[0]:>8s} - {p[1]:<20s} full {full:+.5f} | public diff sd {pdd.std():.5f} | pub-minus-priv of diff sd {np.std(dd[p]):.5f} | P(public diff < 0) {(pdd < 0).mean():.2f} | spearman {np.corrcoef(F[p[0]], F[p[1]])[0,1]:.4f}")
