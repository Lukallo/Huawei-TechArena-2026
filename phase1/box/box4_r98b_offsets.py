#!/usr/bin/env python3
"""box4 R98b (Marsellus 22:18; osprey down): osprey's R98 offset sweep (box/osprey_r98_offsets.py) extended with the arm forms and the
bootstrap gate of Marsellus's 21:41 offset safety rules, on the COMBO14A base (BASE=14b switches to arm B's member set).
Base per house half (default_rng(0), 2 reps x 2 event halves, as gate.py / pretest.py / osprey_r98): Caruana-48 refit on the TRAIN half
over the base member set (combo13s' 18 kept + pool members via osprey_r67_iw's md5-checked loader, + box6_r84s4 [+ l15_l14b3xm, box4_j26c,
l15_l14c0m for 14b]), post = probit(rank(blend)) + R + 0.105 J (shipped a2 form) + 0.07 * fm_f24 (the shipped offset).
Candidate c: z = standardised probit(rank(c)) over the pool val rows; m = z's event mean (broadcast), d = z - m. Arms:
  ADD    base + g z        MEAN  base + g m        DEMEAN  base + g d        SPLIT  base + g1 m + g2 d   (g1, g2 picked jointly)
g picked on the train half from GRID (0 .. 0.2; the [0, 2 x picked] clip is moot inside the grid), test-half delta vs the half's base.
'box6_r84s4(offset)': base WITHOUT the R84 member + R84 as an offset, vs the base WITH it.
Bootstrap gate (21:41 rule 1): on the SHIPPED combo14a val side (box2_combo14a_va.npy, offset included) + g_bar x arm (g_bar = mean of the
4 half-picked g's), 1000 event resamples (event-weighted Mann-Whitney AUC): keep only if P(delta > 0) >= 0.85 and p10 > 0.
  ZD=../box4_r98/c13s M=../box4_r98/c13/m R89=../box4_r98/r89 BASE=14a python box/box4_r98b_offsets.py
"""
import multiprocessing as mp
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

os.environ.setdefault("ZD", "../box4_r98/c13s")
src = open("box/osprey_r67_iw.py").read()
head = src[:src.index("# ---- R67")]
MDIR = os.environ.get("M", "../box4_r98/c13/m")
assert head.count('M = "../box6_dl/c13/m"') == 1
head = head.replace('M = "../box6_dl/c13/m"', f'M = "{MDIR}"')
exec(compile(head, "r67_head", "exec"))                       # RAW / RK / names / y / R / J / post / wblend / ev_of / Z
R89 = os.environ.get("R89", "../box4_r98/r89"); BASE = os.environ.get("BASE", "14a"); NB = int(os.environ.get("NBOOT", 1000))
vri = Z["va_rowidx"]


def load_col(va, rows=None):
    v = np.load(va).ravel().astype(np.float64)
    if rows is not None:
        r = np.load(rows); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
        assert not np.isnan(pos).any(), va; v = v[pos.astype(int)]
    assert len(v) == len(y), (va, len(v)); return v


EXTRA = {"box6_r84s4": (f"{R89}/box6_r84s4_va.npy", f"{R89}/box6_r84s4_Rva.npy")}
if BASE == "14b":
    EXTRA.update({"l15_l14b3xm": (f"{R89}/l15_l14b3xm_va.npy", f"{R89}/l15_l14b3_Rva.npy"),
                  "box4_j26c": (f"{R89}/box4_j26c_va.npy", f"{R89}/box4_j26c_Rva.npy"),
                  "l15_l14c0m": (f"{R89}/l15_l14c0m_va.npy", f"{R89}/l15_l14c0_Rva.npy")})
EX = {k: rankdata(load_col(*p)) / len(y) for k, p in EXTRA.items()}
RKB = np.column_stack([RK] + [EX[k] for k in EXTRA]); namesB = names + list(EXTRA)
F24 = load_col(f"{R89}/fm_f24_va.npy")
R102 = load_col(f"{R89}/box3_r102_va.npy") if BASE in ("P2", "P4", "P5", "P6") else 0.0   # P2 = 14a + 0.02 R102 (box3, standardised)
zst = lambda v: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(v) / (len(v) + 1)))
CANDS = {"box6_r84s4(offset)": EXTRA["box6_r84s4"], "box3_r87lr": (f"{R89}/box3_r87lr_va.npy", f"{R89}/box3_r87lr_Rva.npy"),
         "box4_r86": (f"{R89}/box4_r86_va.npy", f"{R89}/box4_r86_Rva.npy"), "l15_l14c0m": (f"{R89}/l15_l14c0m_va.npy", f"{R89}/l15_l14c0_Rva.npy"),
         "box1_rgxg6c": (f"{R89}/box1_rgxg6c_va.npy", f"{R89}/box1_rgxg6c_Rva.npy"),
         "box6_r84r9192": (f"{R89}/box6_r84r9192_va.npy", f"{R89}/box6_r84r9192_Rva.npy"),
         "box5_r95clogit": (f"{R89}/box5_r95clogit_va.npy", f"{R89}/box5_r95clogit_Rva.npy"),
         "box1_r97D24": (f"{R89}/box1_r97D24_va.npy", f"{R89}/box1_r97D24_Rva.npy"),
         "box1_r97D6": (f"{R89}/box1_r97D6_va.npy", f"{R89}/box1_r97D6_Rva.npy")}
if BASE == "14b":
    CANDS.pop("l15_l14c0m")                                     # a member of 14b
CANDS = {k: p for k, p in CANDS.items() if os.path.exists(p[0]) and (p[1] is None or os.path.exists(p[1]))}
for spec in [x for x in os.environ.get("XCANDS", "").split(",") if x]:   # name:va_file:rva_file (in R89)
    nm, va, rv = spec.split(":"); CANDS[nm] = (f"{R89}/{va}", f"{R89}/{rv}")
if os.environ.get("CAND"):
    CANDS = {k: p for k, p in CANDS.items() if k in os.environ["CAND"].split(",")}
evk, evinv = np.unique(ev_of, return_inverse=True); cnt = np.bincount(evinv)
emean = lambda v: (np.bincount(evinv, weights=v) / cnt)[evinv]
CZ = {}
for k, p in CANDS.items():
    z = zst(load_col(*p)); m = emean(z); CZ[k] = (z, m, z - m)
# P4 = P2 + the shipped box5_r95clogit split offset (box4 R98 recommendation, Marsellus 23:02): 0.147 m + 0.059 (z - m)
z95 = zst(load_col(f"{R89}/box5_r95clogit_va.npy", f"{R89}/box5_r95clogit_Rva.npy")); m95 = emean(z95)
OFF95 = (0.147 * m95 + 0.059 * (z95 - m95)) if BASE in ("P4", "P5", "P6") else 0.0
if BASE in ("P5", "P6"):   # P5 = P4 + 0.034 wolf_w6b (box3 build 00:52)
    OFF95 = OFF95 + 0.034 * load_col(f"{R89}/wolf_w6b_va.npy")
if BASE == "P6":   # P6 = P5 + 0.024 box4_s2pt (pop x taste within offset)
    OFF95 = OFF95 + 0.024 * load_col(f"{R89}/box4_s2pt_va.npy")
if os.environ.get("STAIR"):   # staircase: the candidate's event mean residualised on the f24 / R102 / r95clogit event means (OLS over events)
    Xe = np.column_stack([np.ones(len(evk))] + [np.bincount(evinv, weights=v) / cnt for v in (F24, (R102 if np.ndim(R102) else np.zeros(len(y))), z95)])
    for k in list(CZ):
        z, m, d = CZ[k]; me = np.bincount(evinv, weights=m) / cnt; beta = np.linalg.lstsq(Xe, me, rcond=None)[0]
        mr = (me - Xe @ beta)[evinv]; mr = mr / (mr.std() + 1e-12) * m.std()
        print(f"STAIR {k}: event-mean R^2 on (f24, R102, r95) {1 - ((me - Xe @ beta) ** 2).sum() / ((me - me.mean()) ** 2).sum():.3f}, beta {np.round(beta, 3)}", flush=True)
        CZ[k] = (mr + d, mr, d)
GRID = np.r_[0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2]
rng = np.random.default_rng(0); HALVES = []
for _ in range(2):
    h = np.repeat(rng.random(len(y) // 10) < 0.5, 10); HALVES += [h, ~h]


def caruana(X, yy, steps=48):
    cnt_ = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt_[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt_


def half_base(args):
    h, drop = args; tr = HALVES[h]; cols = [j for j, n in enumerate(namesB) if n != drop]; X = RKB[:, cols]
    w = caruana(X[tr], y[tr]); b = wblend(X, w); out = np.empty(len(y))
    for msk in (tr, ~tr):
        idx = np.flatnonzero(msk); out[msk] = post(b[msk], idx)
    return out + 0.07 * F24 + 0.02 * R102 + OFF95


def pick1(base, v, tr):
    return GRID[int(np.argmax([roc_auc_score(y[tr], base[tr] + g * v[tr]) for g in GRID]))]


def pick2(base, a, b, tr):
    best, bg = -1, (0.0, 0.0)
    for g1 in GRID:
        for g2 in GRID:
            s = roc_auc_score(y[tr], base[tr] + g1 * a[tr] + g2 * b[tr])
            if s > best:
                best, bg = s, (g1, g2)
    return bg


def wauc_boot(s, nb=NB, seed=0):
    """AUC of score s under nb event-level bootstrap resamples (each event's rows weighted by its draw count)."""
    o = np.argsort(s, kind="mergesort"); yo = y[o].astype(float); eo = evinv[o]
    r = np.random.default_rng(seed); out = np.empty(nb)
    for b in range(nb):
        wc = np.bincount(r.integers(0, len(evk), len(evk)), minlength=len(evk)).astype(float); w = wc[eo]
        wp, wn = w * yo, w * (1 - yo); out[b] = (wp * np.cumsum(wn)).sum() / (wp.sum() * wn.sum())
    return out


def run_cand(k):
    z, m, d = CZ[k]; rows = []
    for arm in ("ADD", "MEAN", "DEMEAN", "SPLIT"):
        ds, gs = [], []
        for h in range(4):
            B = BASES_NOR84[h] if k == "box6_r84s4(offset)" else BASES[h]; tr = HALVES[h]; te = ~tr
            if arm == "SPLIT":
                g1, g2 = pick2(B, m, d, tr); s = B + g1 * m + g2 * d; gs.append((g1, g2))
            else:
                v = {"ADD": z, "MEAN": m, "DEMEAN": d}[arm]; g = pick1(B, v, tr); s = B + g * v; gs.append(g)
            ds.append(roc_auc_score(y[te], s[te]) - BASE_TE[h])
        ds = np.array(ds)
        if arm == "SPLIT":
            g1b, g2b = np.mean([g[0] for g in gs]), np.mean([g[1] for g in gs]); full = SHIP + g1b * m + g2b * d; gtxt = f"g1 {g1b:.3f} g2 {g2b:.3f}"
        else:
            gb = float(np.mean(gs)); full = SHIP + gb * {"ADD": z, "MEAN": m, "DEMEAN": d}[arm]; gtxt = f"g {gb:.3f}"
        if k == "box6_r84s4(offset)":
            bt = None
        else:
            bt = wauc_boot(full) - SHIP_BOOT
        rows.append(dict(cand=k, arm=arm, mean=ds.mean(), pos=int((ds > 0).sum()), d=np.round(ds * 1e5).astype(int).tolist(), g=gtxt,
                         p_pos=None if bt is None else float((bt > 0).mean()), p10=None if bt is None else float(np.percentile(bt, 10))))
    return rows


if __name__ == "__main__":
    SHIP = load_col(f"{R89}/box2_combo14a_va.npy") if BASE == "14a" else (load_col(f"{R89}/box2_PROBE_P2_va.npy") + (OFF95 if BASE in ("P4", "P5", "P6") else 0.0) if BASE in ("P2", "P4", "P5", "P6") else load_col(os.environ["SHIP_VA"]))
    with mp.get_context("fork").Pool(8) as P:
        BASES = P.map(half_base, [(h, None) for h in range(4)]); BASES_NOR84 = P.map(half_base, [(h, "box6_r84s4") for h in range(4)])
    BASE_TE = [roc_auc_score(y[~HALVES[h]], BASES[h][~HALVES[h]]) for h in range(4)]
    print(f"combo{BASE} base (+0.07 f24) test-half AUC {np.round(BASE_TE, 5)} mean {np.mean(BASE_TE):.5f}; shipped val side AUC "
          f"{roc_auc_score(y, SHIP):.5f}; candidates {list(CZ)}", flush=True)
    SHIP_BOOT = wauc_boot(SHIP)
    if os.environ.get("JOINT"):   # JOINT=a,b,c: MEAN offsets stacked in that order, g's picked sequentially on each train half
        order = os.environ["JOINT"].split(","); cum = {h: BASES[h].copy() for h in range(4)}; gsum = np.zeros(len(order))
        for i, k in enumerate(order):
            m = CZ[k][1]; ds = []
            for h in range(4):
                tr = HALVES[h]; te = ~tr; g = pick1(cum[h], m, tr); gsum[i] += g / 4; cum[h] = cum[h] + g * m
                ds.append(roc_auc_score(y[te], cum[h][te]) - BASE_TE[h])
            ds = np.array(ds)
            print(f"JOINT MEAN +{k:16s} cumulative {ds.mean():+.5f} ({int((ds > 0).sum())}/4) {np.round(ds * 1e5).astype(int)}e-5  g_bar {gsum[i]:.3f}", flush=True)
        full = SHIP + sum(gsum[i] * CZ[k][1] for i, k in enumerate(order)); bt = wauc_boot(full) - SHIP_BOOT
        print(f"JOINT bootstrap on the shipped 14a val side: P(d>0) {(bt > 0).mean():.3f} p10 {np.percentile(bt, 10):+.6f} mean {bt.mean():+.6f}")
        print("R98B_DONE"); raise SystemExit
    with mp.get_context("fork").Pool(min(len(CZ), 9)) as P:
        allrows = sum(P.map(run_cand, list(CZ)), [])
    df = pd.DataFrame(allrows); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40)
    df["gate"] = [("n/a" if r.p_pos is None else ("PASS" if (r.p_pos >= 0.85 and r.p10 > 0 and r.pos == 4) else "-")) for r in df.itertuples()]
    print(df.to_string(index=False, formatters={"mean": "{:+.5f}".format}))
    df.to_csv(f"research_notes/2026-11-03_box4_r98b_{BASE}.tsv", sep="\t", index=False)
    print("R98B_DONE")
