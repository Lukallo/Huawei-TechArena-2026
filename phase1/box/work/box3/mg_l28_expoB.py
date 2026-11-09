#!/usr/bin/env python3
"""loop-magpie L28: history-as-exposure block (feinmaster F1 `ex_cos_B`) for the L15 head, as an EXTRA expo npz.

For every cutoff the head needs (val: training blocks c_1..c_3 + test cutoff C4; final: c_1..c_6 + C7), keyed by exactly
the production cache's rows (Rtr = {PRE}Rtr.npy / final_Rtr.npy, Rte = {PRE}Rva.npy / final_Rev.npy, same order as
expo_{mode}.npz's Ftr / Ate), it computes:
  old = r5b_expo.exposure_feats' ex_cos / ex1_17 / ex_nimp (base impressions with e_ts < c + the target slates; SVD k=24)
  B   = the same with each target user's HISTORY items added as extra exposure samples, to the SVD matrix AND to the
        profile sum / count (Nihal's fm_f1_histexpo.py feats_aug(add_to_M=True), loop-feinmaster).
        History = the entries of the user's first target event in the frame with h_ts < T0 (all < c, asserted); entries in
        [T0, c) are clicks of earlier train events and so already base impressions (their coverage is printed), entries
        >= c are never read (HCUT rule).
Columns (names, prefixed xp_ by mg_head): exB_cos, exB_dot (= the B version of ex1_17), exB_nimp, exB_gap = exB_cos - ex_cos,
cen_ex_cos, cen_exB_cos, cen_exB_gap (cen = minus the event's 10-row mean, divided by the TRAINING-frame sd; constants in
the npz as cen_sd).

  MODE=val|final CACHE=<cache dir> [PRE=v_] [EXPO=<expo_{mode}.npz>] OUT=<path.npz> [LEAKTEST=1] python mg_l28_expoB.py

EXPO (optional, recommended): the head's production expo file; the recomputed old ex_cos / ex1_17 / ex_nimp must match its
columns row by row (corr > 0.999): this proves the row alignment and the identical base set. LEAKTEST=1 (val): recompute
training block 1 with every train slate item at/after c_1 (except the target rows' own slates), every history item
at/after T0 and every label randomised; the columns must not move. Writes OUT atomically with Ftr, Ate, names, Rtr, Rte,
mode, cuts, cen_sd. Labels (r_click) are never read except to randomise them in LEAKTEST.
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5b_expo import first_event_mask, _unit, NU, NI  # noqa: E402

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
F32 = np.float32; K = 24; PW = 0.5
DAY, T0 = 86400, 1737331200
MODE = os.environ.get("MODE", "val"); assert MODE in ("val", "final"), MODE
CACHE = os.environ["CACHE"]; PRE = os.environ.get("PRE", "v_") if MODE == "val" else "final_"
OUT = os.environ["OUT"]; EXPO = os.environ.get("EXPO", ""); D = os.environ.get("DATA_DIR", "data")
LEAKTEST = int(os.environ.get("LEAKTEST", 0))
NTR_DAYS = 3 if MODE == "val" else 6; TEST_DAY = NTR_DAYS + 1
END_TR = T0 + (4 if MODE == "val" else 7) * DAY
NAMES = ["exB_cos", "exB_dot", "exB_nimp", "exB_gap", "cen_ex_cos", "cen_exB_cos", "cen_exB_gap"]
KEEP = ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")
_z = np.load(f"{D}/train.npz"); T = {k: _z[k] for k in KEEP if k in _z.files}
_z = np.load(f"{D}/eval.npz") if MODE == "final" else None
E = {k: _z[k] for k in KEEP if k in _z.files} if MODE == "final" else None
r_ts = T["e_ts"][T["r_ev"]]


def seg_idx(off, ev):
    """indices of the history entries of events ev (h_off segments), and the event position of each."""
    n = (off[ev + 1] - off[ev]).astype(np.int64)
    pos = np.repeat(np.arange(len(ev)), n)
    idx = np.repeat(off[ev].astype(np.int64) - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(int(n.sum()))
    return idx, pos


def feats(base_u, base_i, tgt_u, tgt_i, fm, xu, xi):
    """r5b_expo.exposure_feats' ex_cos / ex1_17 / ex_nimp with extra pairs (xu, xi) in M and in the profile sum / count
    (= fm_f1_histexpo.feats_aug(add_to_M=True)); with empty extras it IS the production computation."""
    su = np.r_[base_u, tgt_u[fm], xu]; si = np.r_[base_i, tgt_i[fm], xi]
    key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** PW) @ M @ sp.diags(1 / np.maximum(cc, 1) ** PW)
    _, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0)
    o = np.argsort(-s); Fi = _unit(Vt[o].T * np.sqrt(s[o])).astype(F32)
    del M, Mn
    bu, bi = np.r_[base_u, xu], np.r_[base_i, xi]
    nb = np.bincount(bu, minlength=NU).astype(F32)
    Pb = np.zeros((NU, K), F32); np.add.at(Pb, bu, Fi[bi])
    fi = Fi[tgt_i]; own = fi.reshape(-1, 10, K).sum(1)
    eu = (Pb[tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] + 10)[:, None]
    return {"cos": ((eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)).astype(F32),
            "dot": (eu[:, 1:17] * fi[:, 1:17]).sum(1).astype(F32),
            "nimp": np.log1p(nb[tgt_u]).astype(F32)}


def block(c, rows, src, A=None):
    """columns (uncentred) for target rows `rows` of source `src` (T or E) at cutoff c. A = train arrays (perturbed in
    LEAKTEST), default T."""
    A = A or T
    S = A if src is T else src
    tr = S["r_ev"][rows].reshape(-1, 10); assert (tr == tr[:, :1]).all(), "target rows are not 10-row events"
    ev = tr[:, 0]
    u = S["r_user"][rows].astype(np.int64); it = S["r_item"][rows].astype(np.int64)
    ts = S["e_ts"][S["r_ev"][rows]]
    assert (ts >= c).all(), "a target event lies before its cutoff"
    fm = first_event_mask(u, ts)
    rts = A["e_ts"][A["r_ev"]]
    mb = rts < c                                                   # base impressions strictly before the cutoff
    base_u, base_i = A["r_user"][mb].astype(np.int64), A["r_item"][mb].astype(np.int64)
    fev = ev[fm.reshape(-1, 10)[:, 0]]                              # each target user's first target event
    hidx, hpos = seg_idx(S["h_off"], fev)
    hts = S["h_ts"][hidx]; hu = S["e_user"][fev][hpos].astype(np.int64); hi = S["h_item"][hidx].astype(np.int64)
    assert len(np.unique(S["e_user"][fev])) == len(fev), "first target events are not one per user"
    keep = hts < T0                                                 # warm-up history: not in any train slate
    assert (hts[keep] < c).all()
    mid = (hts >= T0) & (hts < c)                                  # [T0, c): already base impressions (check only)
    cov = float(np.isin(hu[mid] * NI + hi[mid], np.unique(base_u * NI + base_i)).mean()) if mid.any() else 1.0
    xu, xi = hu[keep], hi[keep]
    nx = np.bincount(xu, minlength=NU)
    say(f"  cut {(c - T0) // DAY}: {len(rows):,} rows, base {len(base_u):,}, extra history pairs {len(xu):,} for "
        f"{int((nx > 0).sum()):,} users; [T0,c) history entries {int(mid.sum()):,} (in base {cov:.4f}), "
        f">= c ignored {int((hts >= c).sum()):,}")
    Fo = feats(base_u, base_i, u, it, fm, np.zeros(0, np.int64), np.zeros(0, np.int64))
    Fb = feats(base_u, base_i, u, it, fm, xu, xi)
    assert (Fb["nimp"] >= Fo["nimp"] - 1e-6).all(), "exB_nimp < ex_nimp"
    z = nx[u] == 0
    assert np.allclose(Fb["nimp"][z], Fo["nimp"][z]), "exB_nimp != ex_nimp for a user with no extra history"
    say(f"    corr(ex_cos, exB_cos) {np.corrcoef(Fo['cos'], Fb['cos'])[0, 1]:.4f}, rows with extras {float((~z).mean()):.3f}")
    return Fo, Fb


def cen(v):
    vv = v.reshape(-1, 10)
    return (vv - vv.mean(1, keepdims=True)).ravel()


# ---------------------------------------------------------------- rows (as mg_head.run_head)
Rtr = np.load(f"{CACHE}/{PRE}Rtr.npy").astype(np.int64)
if MODE == "val":
    Rte = np.load(f"{CACHE}/{PRE}Rva.npy").astype(np.int64); te_src = T
else:
    Rte = np.load(f"{CACHE}/final_Rev.npy").astype(np.int64); te_src = E
    assert E["e_ts"].min() >= END_TR and r_ts.max() < END_TR and len(Rte) == len(np.unique(Rte))
ets = r_ts[Rtr]
blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(starts):
    blk[s:] = b + 1
assert np.unique(blk).tolist() == list(range(1, NTR_DAYS + 1)) and (starts % 10 == 0).all(), "cache blocks"
for d in range(1, NTR_DAYS + 1):
    e = ets[blk == d]; assert (e >= T0 + d * DAY).all() and (e < END_TR).all(), f"block {d} outside [c_{d}, end)"
say(f"{MODE}: train rows {len(Rtr):,} in blocks {[(d, int((blk == d).sum())) for d in range(1, NTR_DAYS + 1)]}, "
    f"test rows {len(Rte):,}")

raw_tr = {k: np.zeros(len(Rtr), F32) for k in ("ex_cos", "ex_dot", "ex_nimp", "exB_cos", "exB_dot", "exB_nimp")}
raw_te = {}


def put(dst, at, Fo, Fb):
    for k in ("cos", "dot", "nimp"):
        if at is None:
            dst["ex_" + k], dst["exB_" + k] = Fo[k], Fb[k]
        else:
            dst["ex_" + k][at], dst["exB_" + k][at] = Fo[k], Fb[k]


for d in range(1, NTR_DAYS + 1):
    m = np.flatnonzero(blk == d)
    Fo, Fb = block(T0 + d * DAY, Rtr[m], T)
    put(raw_tr, m, Fo, Fb)
    if LEAKTEST and d == 1:
        rng = np.random.default_rng(12345); c1 = T0 + DAY
        P = dict(T); fut = r_ts >= c1
        own = np.zeros(len(r_ts), bool); own[Rtr[m]] = True
        mm = fut & ~own
        P["r_item"] = T["r_item"].copy(); P["r_item"][mm] = rng.integers(0, NI, int(mm.sum())).astype(T["r_item"].dtype)
        P["r_click"] = T["r_click"].copy(); P["r_click"][fut] = rng.integers(0, 2, int(fut.sum())).astype(T["r_click"].dtype)
        mh = T["h_ts"] >= T0
        P["h_item"] = T["h_item"].copy(); P["h_item"][mh] = rng.integers(0, NI, int(mh.sum())).astype(T["h_item"].dtype)
        say(f"LEAKTEST: randomised {int(mm.sum()):,} slate items, {int(fut.sum()):,} labels at/after c_1 and "
            f"{int(mh.sum()):,} history items at/after T0; recomputing block 1")
        Go, Gb = block(c1, Rtr[m], P, A=P)
        for k in ("cos", "dot", "nimp"):
            for a, b_, tag in ((Fo[k], Go[k], "ex_"), (Fb[k], Gb[k], "exB_")):
                dif = float(np.abs(a.astype(np.float64) - b_).max())
                assert dif <= 1e-4, f"LEAKTEST FAILED: {tag}{k} moved by {dif:.3g}"
        print("LEAKTEST_OK", flush=True)
        del P, Go, Gb
Fo, Fb = block(END_TR, Rte, te_src)
put(raw_te, None, Fo, Fb)

# ---------------------------------------------------------------- alignment check vs the production expo file
if EXPO:
    z = np.load(EXPO); en = [str(x) for x in z["names"]]
    assert z["Ftr"].shape[0] == len(Rtr) and z["Ate"].shape[0] == len(Rte), "EXPO rows differ from the cache rows"
    for mine, theirs in (("ex_cos", "ex_cos"), ("ex_dot", "ex1_17"), ("ex_nimp", "ex_nimp")):
        if theirs not in en:
            say(f"  EXPO has no {theirs}: not checked"); continue
        j = en.index(theirs)
        for tag, a, b_ in (("train", raw_tr[mine], z["Ftr"][:, j]), ("test", raw_te[mine], z["Ate"][:, j])):
            r = np.corrcoef(a, b_.astype(np.float64))[0, 1]
            say(f"  EXPO check {theirs} {tag}: corr {r:.6f}, max abs diff {float(np.abs(a - b_).max()):.2e}")
            assert r > float(os.environ.get("EXPO_CORR_MIN", 0.999)), f"recomputed {theirs} does not match {EXPO} ({tag} corr {r:.4f}): row order / base set differ"
    del z

# ---------------------------------------------------------------- columns
def assemble(R, sd=None):
    gap = R["exB_cos"] - R["ex_cos"]
    C = {"exB_cos": R["exB_cos"], "exB_dot": R["exB_dot"], "exB_nimp": R["exB_nimp"], "exB_gap": gap,
         "cen_ex_cos": cen(R["ex_cos"]), "cen_exB_cos": cen(R["exB_cos"]), "cen_exB_gap": cen(gap)}
    if sd is None:                                                   # training-frame constants only
        sd = {k: float(C[k].std()) + 1e-9 for k in ("cen_ex_cos", "cen_exB_cos", "cen_exB_gap")}
    for k, s in sd.items():
        C[k] = C[k] / s
    return np.column_stack([C[n] for n in NAMES]).astype(F32), sd


Ftr, sd = assemble(raw_tr); Ate, _ = assemble(raw_te, sd)
assert Ftr.shape == (len(Rtr), len(NAMES)) and Ate.shape == (len(Rte), len(NAMES))
assert np.isfinite(Ftr).all() and np.isfinite(Ate).all(), "non-finite expoB cell"
for j, n in enumerate(NAMES):
    say(f"  {n:12s} train mean {Ftr[:, j].mean():+.4f} sd {Ftr[:, j].std():.4f} | test mean {Ate[:, j].mean():+.4f} "
        f"sd {Ate[:, j].std():.4f}")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
tmp = OUT + ".tmp.npz"
np.savez(tmp, Ftr=Ftr, Ate=Ate, names=np.array(NAMES), Rtr=Rtr, Rte=Rte, mode=MODE,
         cuts=np.array([T0 + d * DAY for d in range(1, TEST_DAY + 1)], np.int64),
         cen_sd=np.array([sd[k] for k in ("cen_ex_cos", "cen_exB_cos", "cen_exB_gap")]))
os.replace(tmp, OUT)
say(f"EXPOB_OK wrote {OUT}: {len(NAMES)} columns {NAMES}, train {Ftr.shape}, test {Ate.shape}")
