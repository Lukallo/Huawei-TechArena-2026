#!/usr/bin/env python3
"""osprey R98: diverse-but-weak members as fixed probit OFFSETS on the combo14b base, honest nested on the house halves.
Base per house half (default_rng(0), 2 reps x 2 event halves, as box/gate.py / pretest.py): Caruana-48 refit on the TRAIN half over the
combo14b member set (combo13s' kept + pool members, md5-checked loader from osprey_r61_space.py, + box6_r84s4, l15_l14b3xm, box4_j26c,
l15_l14c0m), post = probit(rank(blend)) + R + 0.105 J (the shipped a2 form) + 0.07 * fm_f24 (box2's offset).
Candidate c: z = standardised probit(rank(c)); g picked on the train half from GRID by AUC of base + g z; test-half delta vs base.
Arms: each candidate alone; 'R84s4 as offset INSTEAD of member' (base without R84s4 + its offset) vs the base; one JOINT arm with
every candidate >= +0.00003 (g's picked sequentially on the train half, in order of individual gain).
  python box/osprey_r98_offsets.py
"""
import json
import multiprocessing as mp
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

os.environ.setdefault("ZD", "../box6_dl/c13s")
src = open("box/osprey_r67_iw.py").read()
head = src[:src.index("# ---- R67")]          # loader: RAW / RK / names / y / R / J / post / wblend (combo13s members)
exec(compile(head, "r67_head", "exec"))
R89 = "../box6_dl/r89"; TMP = "../box6_tmp/r10"
vri = Z["va_rowidx"]


def load_col(va, rows=None):
    v = np.load(va).ravel().astype(np.float64)
    if rows is not None:
        r = np.load(rows); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
        assert not np.isnan(pos).any(), va; v = v[pos.astype(int)]
    assert len(v) == len(y); return v


EXTRA = {"box6_r84s4": (f"{TMP}/box6_r84s4_va.npy", None), "l15_l14b3xm": (f"{R89}/l15_l14b3xm_va.npy", f"{R89}/l15_l14b3_Rva.npy"),
         "box4_j26c": (f"{R89}/box4_j26c_va.npy", f"{R89}/box4_j26c_Rva.npy"), "l15_l14c0m": (f"{R89}/l15_l14c0m_va.npy", f"{R89}/l15_l14c0_Rva.npy")}
EX = {k: rankdata(load_col(*p)) / len(y) for k, p in EXTRA.items()}
RKB = np.column_stack([RK] + [EX[k] for k in EXTRA]); namesB = names + list(EXTRA)
F24 = load_col(f"{R89}/fm_f24_va.npy")
zst = lambda v: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(v) / (len(v) + 1)))
tsv = pd.read_csv("research_notes/2026-11-03_osprey_r89_frontier.tsv", sep="\t")
skip = set(f"{k}_va.npy" for k in list(EXTRA) + ["fm_f24"]) | {"box2_combo13s_va.npy"}
low = tsv[(tsv.note.isna() | (tsv.note == "")) & ~tsv.name.str.startswith("box2_combo") & ~tsv.name.isin(skip)].sort_values("rho").head(10)
CANDS = {"box6_r84s4(offset)": (f"{TMP}/box6_r84s4_va.npy", None), "box3_r87lr": (f"{R89}/box3_r87lr_va.npy", f"{R89}/box3_r87lr_Rva.npy"),
         "box4_r86": (f"{R89}/box4_r86_va.npy", f"{R89}/box4_r86_Rva.npy"), "l15_l14c0m(offset)": EXTRA["l15_l14c0m"],
         "box1_rgxg6c": (f"{R89}/box1_rgxg6c_va.npy", f"{R89}/box1_rgxg6c_Rva.npy"), "box6_r84r9192": (f"{R89}/box6_r84r9192_va.npy", f"{R89}/box6_r84r9192_Rva.npy")}
for _, r in low.iterrows():
    nm = r["name"][:-len("_va.npy")]
    if nm not in CANDS:
        rows = None if r["rows"] == "POOL" else f"{R89}/{r['rows']}"
        CANDS[nm] = (f"{R89}/{r['name']}", rows)
CZ = {k: zst(load_col(*p)) for k, p in CANDS.items()}
GRID = np.r_[0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2]
rng = np.random.default_rng(0); HALVES = []
for _ in range(2):
    h = np.repeat(rng.random(len(y) // 10) < 0.5, 10); HALVES += [h, ~h]


def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt


def half_base(h, drop=None):
    tr = HALVES[h]; cols = [j for j, n in enumerate(namesB) if n != drop]; X = RKB[:, cols]
    w = caruana(X[tr], y[tr]); b = wblend(X, w)
    out = np.empty(len(y))
    for m in (tr, ~tr):           # the rank transform is applied within each half (as the shipped post does on its own rows)
        idx = np.flatnonzero(m); out[m] = post(b[m], idx)
    return out + 0.07 * F24


def pick(base, z, tr):
    return GRID[int(np.argmax([roc_auc_score(y[tr], base[tr] + g * z[tr]) for g in GRID]))]


if __name__ == "__main__":
    with mp.get_context("fork").Pool(5) as P:
        BASES = P.map(half_base, range(4)); BASES_noR84 = P.map(lambda h: half_base(h, "box6_r84s4"), range(4)) if False else None
    BASES_noR84 = [half_base(h, "box6_r84s4") for h in range(4)]
    base_te = [roc_auc_score(y[~HALVES[h]], BASES[h][~HALVES[h]]) for h in range(4)]
    print(f"combo14b base (+0.07 f24) test-half AUC {np.round(base_te, 5)} mean {np.mean(base_te):.5f}")
    res = {}
    for nm, z in CZ.items():
        d, gs = [], []
        for h in range(4):
            B = BASES_noR84[h] if nm == "box6_r84s4(offset)" else BASES[h]; tr = HALVES[h]; te = ~tr
            g = pick(B, z, tr); gs.append(g); d.append(roc_auc_score(y[te], B[te] + g * z[te]) - base_te[h])
        d = np.array(d); res[nm] = (d.mean(), int((d > 0).sum()), np.mean(gs), d)
        print(f"  {nm:34s} offset ADD over base {d.mean():+.5f} ({int((d > 0).sum())}/4) {np.round(d * 1e5).astype(int)}e-5  g {np.round(gs, 3)}")
    good = [k for k, v in sorted(res.items(), key=lambda kv: -kv[1][0]) if v[0] >= 3e-5 and k != "box6_r84s4(offset)"]
    if good:
        d = []
        for h in range(4):
            tr = HALVES[h]; te = ~tr; B = BASES[h].copy()
            for k in good:
                g = pick(B, CZ[k], tr); B = B + g * CZ[k]
            d.append(roc_auc_score(y[te], B[te]) - base_te[h])
        d = np.array(d); print(f"JOINT {good}: {d.mean():+.5f} ({int((d > 0).sum())}/4) {np.round(d * 1e5).astype(int)}e-5")
    else:
        print("JOINT: no candidate >= +0.00003")
    print("R98_DONE")
