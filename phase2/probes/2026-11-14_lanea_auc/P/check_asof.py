"""Brute-force check of RivalPop as-of values on random GBDT training rows (split A, B) + serving values."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import laneP_rivalpop as L
offer = L.offer
rows, *_ = L.R.load(sys.argv[1])
for split in "AB":
    cut, _ = L.LA.cut_of(rows, split)
    tr = rows.subset_events(np.flatnonzero(rows.ev_ts < cut))
    m = L.RivalPop(lib="lgb", device="cpu"); m._prep(tr, cut)
    grp = m._row_users(tr, cut)
    it = np.concatenate([g[0] for g in grp]); us = np.concatenate([g[1] for g in grp]); tq = np.concatenate([g[2] for g in grp])
    cu, ci, ct = offer.click_log(tr); k = ct < cut; cu, ci, ct = cu[k], ci[k], ct[k]
    rng = np.random.default_rng(1); q = rng.choice(len(it), 400, replace=False)
    v = m._vals(us[q], it[q], tq[q]); err = 0; nz = 0
    for j, r in enumerate(q):
        b = ct < tq[r]
        others_i = set(cu[b & (ci == it[r])].tolist()) - {int(us[r])}
        others = set(cu[b].tolist()) - {int(us[r])}
        bf = len(others_i) / max(len(others), 1); nz += bf > 0
        err = max(err, abs(bf - v[j]))
    print(f"split {split}: GBDT rows {len(it):,}; 400 sampled rows, {nz} nonzero; max abs err {err:.2e}")
    # serving: distinct users per item over the window
    allu = len(set(cu.tolist())); qi = rng.choice(np.unique(ci), 50)
    n = np.bincount(m._P["fi"], minlength=rows.n_items)
    e2 = max(abs(len(set(cu[ci == i].tolist())) - n[i]) for i in qi)
    print(f"  serving counts: users {allu} vs {len(m._P['ufu'])}; max item count err {e2}")
