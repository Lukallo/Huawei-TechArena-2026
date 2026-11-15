#!/usr/bin/env python3
"""#147 for round 4: tie-break inside MDE, per PREREG.md (same dir).

  python mde_tie.py R4FAST_SOLUTION_PY ROUND2_DIR

R4FAST_SOLUTION_PY = luka/r3-newmodel e523da80 phase2/r3new/r4fast/solution.py (read, patched in memory: ONE line, the
sort inside _missdecay.build, gets a tie-break key between sc and lseq). Config cand MDW5. Scored as #162 / Nihal's a8.py:
round-2 clicked pooled slates matched to x_pred rows by (user, timestamp); lower bound + both-on h2h, user bootstrap.
"""
import hashlib
import sys
import types

import numpy as np
import pandas as pd

SOL, R = sys.argv[1], sys.argv[2]
I = R + "/phase-2-round-2-input"
T2 = 1736812800
MDW5 = {"K": 1, "BURNT_SKIP": 0, "REPEAT_RECLICKED": 0, "COLD_RULE": "clicks", "WARM_RULE": "missdecay", "warm_m": 0.1,
        "warm_d": 0.1, "warm_early_h": 36, "warm_early_m": 0.2, "warm_early_d": 0.1, "NU_WINDOW_DAYS": 5}

src = open(SOL).read()
OLD = 'Q = P.assign(sc=sc).sort_values(["user_id", "sc", "lseq"], ascending=[True, False, False])'
NEW = ('Q = P.assign(sc=sc, tk=_TIE(P)).sort_values(["user_id", "sc", "tk", "lseq"], '
       'ascending=[True, False, False, False])')
assert src.count(OLD) == 1, "r4fast changed: the build() sort line is not where expected"
sol = types.ModuleType("sol")
sol.__file__ = SOL
exec(compile(src.replace(OLD, NEW), SOL, "exec"), sol.__dict__)

fb = pd.read_parquet(I + "/feedback_long.parquet", columns=["user_id", "itemID", "timestamp", "clicked"])
fb["clicked"] = fb.clicked.fillna(0).astype(int)
g = fb.clicked.mean()
it = fb.groupby("itemID").clicked.agg(["sum", "size"])
CTR = ((it["sum"] + 50 * g) / (it["size"] + 50)).to_dict()
GP = fb[(fb.clicked == 1) & (fb.timestamp >= fb.timestamp.max() - 5 * 86400)].itemID.value_counts().to_dict()
TIES = {
    "T0 recent (shipped)": lambda P: np.zeros(len(P)),
    "T1 ctr": lambda P: P.itemID.map(CTR).fillna(0).values,
    "T2 gamepop": lambda P: P.itemID.map(GP).fillna(0).values,
    "T3 oldest (contrast)": lambda P: -P.lseq.values.astype(float),
}

L = pd.read_csv(R + "/phase-2-round-2-labels.csv.gz")
L = L[L.timestamp >= T2]
L = L[L.groupby("event_id").clicked.transform("sum") > 0]
x = pd.read_parquet(I + "/x_pred.parquet")
ev = (L.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]].merge(x, on=["user_id", "timestamp"])
      .drop_duplicates("event_id"))
key = L.drop_duplicates(["event_id", "itemID"]).set_index(["event_id", "itemID"]).clicked
u = ev.user_id.values
half = np.array([int(hashlib.md5(s.encode()).hexdigest(), 16) % 2 for s in u]).astype(bool)
uu, inv = np.unique(u, return_inverse=True)
W = [np.bincount(np.random.default_rng(b).integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for b in range(200)]


def se(v, m=None):
    m = np.ones(len(v), bool) if m is None else m
    return float(np.std([(w[m] * v[m]).sum() / max(w[m].sum(), 1) for w in W]))


res = {}
for name, f in TIES.items():
    sol._TIE = f
    s = dict(sol.SETTINGS)
    s.update(MDW5)
    p = sol._picks(I, s).set_index("rowid").itemID
    allp = p.copy()
    pk = ev.rowid.astype(str).map(p).values
    wv = key.reindex(pd.MultiIndex.from_arrays([ev.event_id.values, pk])).values
    res[name] = (pk, ~np.isnan(wv), np.nan_to_num(wv), allp)

b = res["T0 recent (shipped)"]
print(f"clicked round-2 slates matched to x_pred rows: {len(ev):,}; users {len(uu):,}")
print(f"T0 (= MDW5 as shipped candidate) LB {b[2].mean():.4f} +- {se(b[2]):.4f}, on-slate {b[1].mean():.3f}")
print("\n| tie-break | x_pred rows changed | clicked rows changed | dLB vs T0 (z) | halves | both-on n | h2h d (z) |")
print("|---|---|---|---|---|---|---|")
for name, (pk, on, lb, allp) in res.items():
    if name.startswith("T0"):
        continue
    d = lb - b[2]
    s_ = se(d)
    ch_all = (allp.reindex(b[3].index) != b[3]).mean()
    df = pk != b[0]
    bo = df & on & b[1]
    hd = d[bo].mean() if bo.sum() else 0.0
    hs = se(d, bo) if bo.sum() > 30 else float("nan")
    print(f"| {name} | {ch_all:.4f} | {df.mean():.4f} | {d.mean():+.4f} ± {s_:.4f} ({d.mean() / (s_ + 1e-12):+.1f}) | "
          f"{d[half].mean():+.4f} / {d[~half].mean():+.4f} | {bo.sum()} | {hd:+.3f} ± {hs:.3f} ({hd / (hs + 1e-12):+.1f}) |")
