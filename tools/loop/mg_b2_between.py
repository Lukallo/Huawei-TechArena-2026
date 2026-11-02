#!/usr/bin/env python3
"""B2 (BIGSTEP.md §2 B2): between-event audit of the shipped refit blend (box_r7joint_refit), with a stop rule.
Evaluation only (Caruana step counts over fixed val columns + isotonic calibration); no model fitting, val files only.

Run from the BOX repo root (reads adx/pool_rg/pool_r6_rg.{npz,json}, box/kept.json, data/train.npz, data/eval.npz):

  python tools/loop/mg_b2_between.py [--fams r7joint|all|a,b,..] [--steps 48] [--jobs 8] [--smoke]

Blend = r6_rg pool columns (pool_r6_rg.json) + the J8 r7joint kept families (as mg_l31_blendbake.py / box/refit_write.py),
rank-normalised as box/gate.py (Box from mg_l18_kept_honest.py). Honest rebuild: house folds (box/gate.py: rng =
default_rng(0), 2 reps x 2 event halves); Caruana-48 (house rule) fitted on the train half, scored on the test half, so
every val event gets one honest refit score per rep. Also the full-val in-sample refit (= the shipped weights; expect
~0.8183) and, when box_r7joint_refit.csv exists, the rank corr of its eval blend vs that file (proves the rebuild).

On every test half (and for two references: the fixed-weight r7joint blend and the r6_rg pool alone):
  (a) global AUC, mean within-event AUC (events with 1-9 clicks).
  (b) isotonic p(s) cross-fitted by event (2 inner halves of the test half); S_e = sum p per event; has-click AUC of
      S_e (pool reference 0.6737); P(any)-only AUC; share q = p / S_e.
  (c) lambda scan: AUC of log q + lambda log S_e (= log p + (lambda - 1) log S_e; + 1e-9 s as a tie-breaker) for
      lambda in {0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5}; lambda* chosen on one inner half, scored on the other, gain vs
      lambda = 1 on the scoring half (8 directions = 4 test halves x 2). lambda = 0 (share-only) for reference.
  (d) cohort calibration, per rep over all events (each scored once per rep), averaged over the 2 reps: mean S_e vs
      realised has-click rate for u_imp = 0 / h_len = 0 / h 1-4 / delay >= 48 h / u_imp >= 300 / 0, 1, 2+ in-history
      candidates / fold-in-only users (no train impression and no click < C4: L1/L14 fold-in path) / events holding
      rgxe's mean-filled rows (modal-value rows of the rgxe val file, >= --fill-min copies).
  (e) pair decomposition of global AUC: same-event pairs (within) vs cross-event pairs, split into positives vs rows of
      no-click events and positives vs skips of other clicked events; shares x AUCs sum to the global AUC.
Stop rule (PASS = something to build): cross-fit lambda* gain >= +0.0003, OR a cohort with >= 2% of events and
|mean S_e - rate| >= 0.03, OR has-click AUC of S_e < 0.670. All FAIL -> between-event CONFIRMED at optimum; stop.
Outputs: --out-md (box/b2_between.md), <work>/b2_scan.tsv, <work>/b2_cohorts.tsv, <work>/b2_pairs.tsv.
--smoke: 6,000 random val events, 8 Caruana steps, outputs under <work>_smoke with _smoke names.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg_l18_kept_honest import Box, auc, caruana  # noqa: E402

R7JOINT = "mg_l1b,k20r5lw6g,mg_l14_b0,l15_l1xm,l15_l14xm,rggen,rgxe"
C4 = 1737676800
PEPS, TIE = 1e-6, 1e-9

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--pool-json")
ap.add_argument("--train", default="data/train.npz")
ap.add_argument("--eval", default="data/eval.npz")
ap.add_argument("--kept", default="box/kept.json")
ap.add_argument("--fams", default="r7joint", help="r7joint | all | comma list of kept.json names")
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--lams", default="0.6,0.8,0.9,1.0,1.1,1.2,1.5")
ap.add_argument("--seed", type=int, default=0, help="house folds use default_rng(seed); 0 = box/gate.py")
ap.add_argument("--cut", type=int, default=C4, help="VAL_DAY=4 cutoff (cohort features)")
ap.add_argument("--fill-fam", default="rgxe")
ap.add_argument("--fill-min", type=int, default=20)
ap.add_argument("--refit-csv", default="box_r7joint_refit.csv")
ap.add_argument("--work", default="box/work/b2")
ap.add_argument("--out-md", default="box/b2_between.md")
ap.add_argument("--jobs", type=int, default=min(5, os.cpu_count() or 1))
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
if A.smoke:
    A.steps = 8
    A.work = A.work.rstrip("/") + "_smoke"
    A.out_md = os.path.join(A.work, "b2_between_smoke.md")
LAMS = [float(x) for x in A.lams.split(",") if x]
assert 1.0 in LAMS, "--lams must contain 1.0"
LAMS_ALL = sorted(set(LAMS) | {0.0})
os.makedirs(A.work, exist_ok=True)
T0 = time.time()

# ---------------------------------------------------------------- columns (as mg_l31_blendbake.py / box/gate.py)
box = Box(A.pool, A.pool_json, train=A.train, eval_npz=A.eval)
kept_all = json.load(open(A.kept)) if os.path.exists(A.kept) else []
KD = {f["name"]: f for f in kept_all}
fams = list(KD) if A.fams == "all" else [s for s in (R7JOINT if A.fams == "r7joint" else A.fams).split(",") if s]
miss = [f for f in fams if f not in KD]
if miss:
    sys.exit(f"--fams names not in {A.kept}: {miss} (kept: {list(KD)})")
names, cols, wfix = [], [], []
for k, w in box.W.items():
    names.append(k); cols.append(box.Z[f"va_{k}"]); wfix.append(float(w))
NPOOL = len(names)
RAWFILL = None
for f in fams:
    raw = box.align_va(KD[f]["val"], KD[f]["val_rows"])
    if f == A.fill_fam:
        RAWFILL = raw
    names.append(f); cols.append(raw); wfix.append(float(KD[f]["w"]))
M = len(names)
WFIX = np.array(wfix)
WPOOL = np.where(np.arange(M) < NPOOL, WFIX, 0.0)
Y_all = box.Y
VRI = box.vri
NE_all = box.N // 10

# smoke: a random subset of events (rank-normalisation then happens on the subset)
if A.smoke:
    sel = np.sort(np.random.default_rng([A.seed, 99]).choice(NE_all, size=min(6000, NE_all), replace=False))
else:
    sel = np.arange(NE_all)
RIDX = (sel[:, None] * 10 + np.arange(10)).ravel()
XR = np.column_stack([rankdata(c[RIDX]) / len(RIDX) for c in cols]).astype(np.float32)
del cols
Y = Y_all[RIDX]
VRI = VRI[RIDX]
EV = box.ev_of[RIDX][::10]
NE, N = len(sel), len(RIDX)
if RAWFILL is not None:
    RAWFILL = RAWFILL[RIDX]
print(f"blend: {M} columns = pool {names[:NPOOL]} + kept {names[NPOOL:]}; {NE:,} events / {N:,} rows"
      f"{' (SMOKE subset)' if A.smoke else ''}; Caruana {A.steps}", flush=True)

# ---------------------------------------------------------------- house folds (box/gate.py: 2 reps x 2 halves)
_rng = np.random.default_rng(A.seed)
HALVES = [_rng.random(NE) < 0.5 for _ in range(2)]
FOLDS = [(r, h) for r in range(2) for h in (0, 1)]


def train_ev(fo):
    if fo == "all":
        return np.ones(NE, bool)
    r, h = fo
    return HALVES[r] if h == 0 else ~HALVES[r]


def rows(ev_mask):
    return np.flatnonzero(np.repeat(ev_mask, 10))


def fit_task(fo):
    itr = rows(train_ev(fo))
    return fo, caruana(XR[itr], Y[itr], A.steps).astype(np.float64)


def pmap(fn, items):
    if A.jobs > 1 and len(items) > 1:
        with mp.get_context("fork").Pool(min(A.jobs, len(items))) as P:
            yield from P.imap_unordered(fn, items, chunksize=1)
    else:
        yield from map(fn, items)


# ---------------------------------------------------------------- metrics
def within_auc(S, Yb):
    R = rankdata(S, axis=1); n1 = Yb.sum(1); ok = (n1 > 0) & (n1 < 10)
    a = ((R * Yb).sum(1)[ok] - n1[ok] * (n1[ok] + 1) / 2) / (n1[ok] * (10 - n1[ok]))
    return float(a.mean())


def pair_decomp(S, Yb):
    """Global AUC = sum over pair types of share x AUC: same-event / pos vs no-click-event rows / pos vs other skips."""
    s, y = S.ravel(), Yb.ravel()
    n1 = int(y.sum()); n0 = len(y) - n1
    R = rankdata(s)
    C = R[y].sum() - n1 * (n1 + 1) / 2
    Re = rankdata(S, axis=1); n1e = Yb.sum(1); n0e = 10 - n1e
    Cw = float(((Re * Yb).sum(1) - n1e * (n1e + 1) / 2).sum()); Pw = float((n1e * n0e).sum())
    has = n1e > 0
    nc_rows = np.repeat(~has, 10)
    sub = y | nc_rows
    n_nc = int(nc_rows.sum())
    a_nc = auc(s[sub], y[sub]) if n_nc else float("nan")
    P_nc = float(n1) * n_nc; C_nc = a_nc * P_nc if n_nc else 0.0
    n0_cl = n0 - n_nc
    P_x = float(n1) * n0_cl - Pw; C_x = C - Cw - C_nc
    P = float(n1) * n0
    out = {"global": (1.0, C / P), "within (same event)": (Pw / P, Cw / Pw if Pw else float("nan")),
           "pos vs no-click-event rows": (P_nc / P, a_nc),
           "pos vs skips of other clicked events": (P_x / P, C_x / P_x if P_x else float("nan")),
           "between (all cross-event)": ((P_nc + P_x) / P, (C_nc + C_x) / (P_nc + P_x))}
    return out


def analyse(s, yb, key):
    """One test half: (a) global/within, (b) cross-fitted isotonic S_e, (c) lambda scan, (e) pair decomposition."""
    S = s.reshape(-1, 10); Yb = yb.reshape(-1, 10); ne = len(S)
    g = np.random.default_rng([A.seed, 4242] + list(key)).random(ne) < 0.5
    p = np.empty_like(S)
    for fm, pm in ((g, ~g), (~g, g)):
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(S[fm].ravel(), Yb[fm].ravel().astype(np.float64))
        p[pm] = iso.predict(S[pm].ravel()).reshape(-1, 10)
    p = np.clip(p, PEPS, 1 - PEPS)
    Se = p.sum(1); has = Yb.any(1)
    lp, lS = np.log(p), np.log(Se)[:, None]
    scan = {}
    for lam in LAMS_ALL:
        z = lp + (lam - 1.0) * lS + TIE * S
        scan[lam] = (auc(z[g].ravel(), Yb[g].ravel()), auc(z[~g].ravel(), Yb[~g].ravel()), auc(z.ravel(), Yb.ravel()))
    lamA = max(LAMS, key=lambda l: (scan[l][0], -abs(l - 1.0)))       # chosen on half A, scored on half B
    lamB = max(LAMS, key=lambda l: (scan[l][1], -abs(l - 1.0)))
    gains = [scan[lamA][1] - scan[1.0][1], scan[lamB][0] - scan[1.0][0]]
    return dict(glob=auc(s, yb), within=within_auc(S, Yb), iso_auc=auc((p + TIE * S).ravel(), yb),
                se_auc=auc(Se, has), pany_auc=auc(np.repeat(Se, 10), yb), mean_Se=float(Se.mean()),
                rate=float(has.mean()), scan=scan, lam_star=(lamA, lamB), gains=gains,
                pairs=pair_decomp(S, Yb), Se=Se, has=has)


# ---------------------------------------------------------------- cohort features (event level, val events only)
def cohort_masks():
    T = np.load(A.train)
    e_user, e_ts, h_off = T["e_user"], T["e_ts"], T["h_off"]
    r_user, r_ts, r_click = T["r_user"], T["r_ts"], T["r_click"]
    eu = e_user[EV].astype(np.int64)
    NU = int(max(r_user.max(), e_user.max())) + 1
    mc = r_ts < A.cut
    u_imp = np.bincount(r_user[mc], minlength=NU)[eu]
    hl_all = np.diff(h_off)
    h_len = hl_all[EV]
    delay_h = (e_ts[EV] - A.cut) / 3600.0
    # in-history candidates: rows of the event whose item is in the event's own history
    r_item = T["r_item"][VRI].astype(np.int64); h_item = T["h_item"]
    NI = int(max(T["r_item"].max(), h_item.max())) + 1
    hl = hl_all[EV].astype(np.int64); starts = h_off[EV].astype(np.int64)
    rep = np.repeat(np.arange(NE), hl)
    pos = np.arange(int(hl.sum())) - np.repeat(np.cumsum(hl) - hl, hl) + np.repeat(starts, hl)
    key_h = rep * NI + h_item[pos].astype(np.int64)
    key_r = np.repeat(np.arange(NE), 10) * NI + r_item
    n_in = np.isin(key_r, key_h).reshape(-1, 10).sum(1)
    # fold-in-only users: no train impression and no click (label or history) before the cutoff
    pre = np.zeros(NU, bool)
    pre[r_user[mc & (r_click > 0)]] = True
    hu = np.repeat(e_user, hl_all); pre[hu[T["h_ts"] < A.cut]] = True
    del T
    try:
        E = np.load(A.eval)
        ehu = np.repeat(E["e_user"], np.diff(E["h_off"])); ok = ehu < NU
        pre[ehu[ok & (E["h_ts"] < A.cut)]] = True
        ev_note = "train + eval histories"
    except Exception as e:  # noqa: BLE001
        ev_note = f"train histories only (eval.npz: {e})"
    new_user = (u_imp == 0) & ~pre[eu]
    Mk = {"all events": np.ones(NE, bool), "u_imp = 0": u_imp == 0, "h_len = 0": h_len == 0,
          "h_len 1-4": (h_len >= 1) & (h_len <= 4), "delay >= 48 h": delay_h >= 48, "u_imp >= 300": u_imp >= 300,
          "0 in-history candidates": n_in == 0, "1 in-history candidate": n_in == 1,
          "2+ in-history candidates": n_in >= 2,
          f"fold-in-only users (no impression/click < cut; {ev_note})": new_user}
    fill_note = "n/a"
    if RAWFILL is not None:
        vals, cnt = np.unique(RAWFILL, return_counts=True)
        if cnt.max() >= A.fill_min:
            frow = RAWFILL == vals[np.argmax(cnt)]
            Mk[f"events with {A.fill_fam} mean-filled rows"] = frow.reshape(-1, 10).any(1)
            fill_note = f"{int(frow.sum())} rows with the modal {A.fill_fam} value {vals[np.argmax(cnt)]:.6g}"
        else:
            fill_note = f"no {A.fill_fam} value repeated >= {A.fill_min} times (max {int(cnt.max())})"
    return Mk, fill_note


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    print(f"[fits] {len(FOLDS) + 1} Caruana-{A.steps} fits (4 house train halves + full val) ...", flush=True)
    WF = dict(pmap(fit_task, FOLDS + ["all"]))
    w_full = WF["all"]
    s_full = XR.astype(np.float64) @ w_full
    ins_refit = auc(s_full, Y)
    fixed_full = auc(XR.astype(np.float64) @ WFIX, Y)
    pool_full = auc(XR.astype(np.float64) @ WPOOL, Y)
    wtxt = {names[i]: int(c) for i, c in enumerate(w_full) if c}
    print(f"full-val in-sample refit {ins_refit:.5f} (shipped ~0.8183), fixed {fixed_full:.5f}, pool {pool_full:.5f}; "
          f"weights {wtxt}", flush=True)

    csv_note = "skipped (smoke)" if A.smoke else f"{A.refit_csv} not found"
    if not A.smoke and os.path.exists(A.refit_csv):
        try:
            P = box.pool_cols("ev")
            Ecols = [P[k][0] for k in names[:NPOOL]] + [box.ev_col(KD[f]["ev"], KD[f]["ev_rows"]) for f in names[NPOOL:]]
            pe = np.column_stack(Ecols) @ w_full
            ref = pd.read_csv(A.refit_csv).set_index("rowid")["predicted_probability"].reindex(box.erid).values
            csv_note = f"rank corr of this full-val refit's eval blend vs {A.refit_csv}: " \
                       f"{float(np.corrcoef(rankdata(ref), rankdata(pe))[0, 1]):.6f} (1.0 = the shipped blend rebuilt)"
        except Exception as e:  # noqa: BLE001
            csv_note = f"check failed: {e}"
    print(f"[rebuild] {csv_note}", flush=True)

    VAR = {"refit (honest)": None, "fixed r7joint": WFIX, "pool r6_rg": WPOOL}
    RES = {}                                                     # (variant, fold) -> analyse dict
    for vn, wv in VAR.items():
        for fo in FOLDS:
            te = ~train_ev(fo); ite = rows(te)
            w = WF[fo] if wv is None else wv
            RES[(vn, fo)] = analyse(XR[ite].astype(np.float64) @ w, Y[ite], (list(VAR).index(vn),) + fo)
        print(f"[analyse] {vn}: done ({(time.time() - T0) / 60:.1f} min)", flush=True)

    def mean_of(vn, k):
        return float(np.mean([RES[(vn, fo)][k] for fo in FOLDS]))

    # ---- (c) lambda scan table
    scan_rows = []
    for vn in VAR:
        for lam in LAMS_ALL:
            scan_rows.append(dict(variant=vn, lam=lam,
                                  auc_half=float(np.mean([RES[(vn, fo)]["scan"][lam][2] for fo in FOLDS])),
                                  d_vs_1=float(np.mean([RES[(vn, fo)]["scan"][lam][2] - RES[(vn, fo)]["scan"][1.0][2]
                                                        for fo in FOLDS]))))
    SCAN = pd.DataFrame(scan_rows)
    stem = "_smoke" if A.smoke else ""
    SCAN.to_csv(f"{A.work}/b2_scan{stem}.tsv", sep="\t", index=False, float_format="%.6g")
    gains = {vn: np.array([g for fo in FOLDS for g in RES[(vn, fo)]["gains"]]) for vn in VAR}
    lstars = {vn: [l for fo in FOLDS for l in RES[(vn, fo)]["lam_star"]] for vn in VAR}

    # ---- (d) cohorts (refit variant; per rep every event once, averaged over reps)
    Mk, fill_note = cohort_masks()
    coh_rows = []
    for cn, m in Mk.items():
        mse, rt, n = [], [], int(m.sum())
        for r in range(2):
            Se = np.full(NE, np.nan); hs = np.zeros(NE, bool)
            for h in (0, 1):
                te = ~train_ev((r, h)); d = RES[("refit (honest)", (r, h))]
                Se[te] = d["Se"]; hs[te] = d["has"]
            if n:
                mse.append(float(Se[m].mean())); rt.append(float(hs[m].mean()))
        if n:
            rate = float(np.mean(rt)); ms = float(np.mean(mse))
            coh_rows.append(dict(cohort=cn, events=n, share=n / NE, mean_Se=ms, rate=rate, delta=ms - rate,
                                 se_rate=math.sqrt(max(rate * (1 - rate), 1e-12) / n)))
        else:
            coh_rows.append(dict(cohort=cn, events=0, share=0.0, mean_Se=float("nan"), rate=float("nan"),
                                 delta=float("nan"), se_rate=float("nan")))
    COH = pd.DataFrame(coh_rows)
    COH.to_csv(f"{A.work}/b2_cohorts{stem}.tsv", sep="\t", index=False, float_format="%.6g")

    # ---- (e) pairs
    pair_rows = []
    for vn in VAR:
        for pt in RES[(vn, FOLDS[0])]["pairs"]:
            pair_rows.append(dict(variant=vn, pair_type=pt,
                                  share=float(np.mean([RES[(vn, fo)]["pairs"][pt][0] for fo in FOLDS])),
                                  auc=float(np.mean([RES[(vn, fo)]["pairs"][pt][1] for fo in FOLDS]))))
    PAIRS = pd.DataFrame(pair_rows)
    PAIRS.to_csv(f"{A.work}/b2_pairs{stem}.tsv", sep="\t", index=False, float_format="%.6g")

    # ---- stop rule (on the honest refit)
    RV = "refit (honest)"
    gmean = float(gains[RV].mean()); gse = float(gains[RV].std(ddof=1) / math.sqrt(len(gains[RV])))
    se_auc = mean_of(RV, "se_auc")
    bad = COH[(COH.cohort != "all events") & (COH.share >= 0.02) & (COH.delta.abs() >= 0.03)]
    c_lam = gmean >= 3e-4
    c_coh = len(bad) > 0
    c_auc = se_auc < 0.670
    any_pass = c_lam or c_coh or c_auc
    pf = lambda b: "PASS" if b else "FAIL"                       # noqa: E731

    L = [f"# B2 between-event audit of the shipped refit blend ({time.strftime('%Y-%m-%d %H:%M')}"
         f"{', SMOKE' if A.smoke else ''})", "",
         f"Blend: pool {names[:NPOOL]} + kept {names[NPOOL:]} ({M} columns), Caruana {A.steps} (house rule). "
         f"{NE:,} val events / {N:,} rows. Honest = weights fit on the house train half (box/gate.py folds, 2 reps x "
         f"2 halves), every number below scored on the test half and averaged over the 4 halves; isotonic and lambda "
         f"cross-fitted on 2 inner event halves of each test half.", "",
         "## Rebuild",
         f"- full-val in-sample refit {ins_refit:.5f} (shipped ~0.8183), fixed-weight r7joint {fixed_full:.5f}, "
         f"pool r6_rg {pool_full:.5f}. Full-val refit weights (/{A.steps}): {wtxt}",
         f"- {csv_note}",
         "- train-half refit weights: " + "; ".join(
             f"r{fo[0]}h{fo[1]} {{" + ", ".join(f"{names[i]}: {int(c)}" for i, c in enumerate(WF[fo]) if c) + "}"
             for fo in FOLDS), "",
         "## (a)/(b) AUCs (mean over the 4 test halves)", "",
         "| variant | global | within (mean/event) | iso p(s) | S_e has-click AUC | P(any)-only | mean S_e | has-click rate |",
         "|---|---|---|---|---|---|---|---|"]
    for vn in VAR:
        L.append(f"| {vn} | {mean_of(vn, 'glob'):.5f} | {mean_of(vn, 'within'):.5f} | {mean_of(vn, 'iso_auc'):.5f} | "
                 f"{mean_of(vn, 'se_auc'):.4f} | {mean_of(vn, 'pany_auc'):.4f} | {mean_of(vn, 'mean_Se'):.4f} | "
                 f"{mean_of(vn, 'rate'):.4f} |")
    L += ["", "Reference: pool S_e has-click AUC 0.6737 (F3 1b); expected for the refit 0.675-0.680.", "",
          "## (c) lambda scan: AUC of log q + lambda log S_e (whole test half, mean over 4; d vs lambda = 1)", "",
          "| lambda | " + " | ".join(VAR) + " |", "|---|" + "---|" * len(VAR)]
    for lam in LAMS_ALL:
        cells = []
        for vn in VAR:
            t = SCAN[(SCAN.variant == vn) & (SCAN.lam == lam)].iloc[0]
            cells.append(f"{t.auc_half:.5f} ({t.d_vs_1:+.5f})")
        L.append(f"| {lam:g}{' (share-only)' if lam == 0 else ''} | " + " | ".join(cells) + " |")
    L += [""]
    for vn in VAR:
        L.append(f"- cross-fit lambda* ({vn}): chosen {lstars[vn]}, gain on the scoring half {gains[vn].mean():+.5f} "
                 f"(naive SE {gains[vn].std(ddof=1) / math.sqrt(len(gains[vn])):.5f}, "
                 f"{int((gains[vn] > 0).sum())}/{len(gains[vn])} > 0)")
    L += ["", "## (d) cohort calibration (honest refit; mean S_e vs realised has-click rate; mean of 2 reps)", "",
          "| cohort | events | share | mean S_e | rate | delta | SE(rate) | flag |", "|---|---|---|---|---|---|---|---|"]
    for _, t in COH.iterrows():
        flag = "**>= 2% and |d| >= 0.03**" if (t.cohort != "all events" and t.share >= 0.02 and abs(t.delta) >= 0.03) \
            else ""
        L.append(f"| {t.cohort} | {int(t.events):,} | {t.share:.3f} | {t.mean_Se:.4f} | {t.rate:.4f} | "
                 f"{t.delta:+.4f} | {t.se_rate:.4f} | {flag} |")
    L += [f"- rgxe fill rows: {fill_note}", "",
          "## (e) pair decomposition of global AUC (share of pos/neg pairs x AUC within that pair type; mean of 4 halves)",
          "", "| pair type | " + " | ".join(f"{vn} share | {vn} AUC" for vn in VAR) + " |",
          "|---|" + "---|---|" * len(VAR)]
    for pt in RES[(RV, FOLDS[0])]["pairs"]:
        cells = []
        for vn in VAR:
            t = PAIRS[(PAIRS.variant == vn) & (PAIRS.pair_type == pt)].iloc[0]
            cells += [f"{t.share:.5f}", f"{t.auc:.5f}"]
        L.append(f"| {pt} | " + " | ".join(cells) + " |")
    L += ["", "Reference (r6_rg era, F3 1a / FM F4): same-event 0.002% of pairs; pos vs no-click rows 39.6% (0.8115); "
          "pos vs other skips 60.4% (0.8214).", "",
          "## Stop rule (PASS = something to build; on the honest refit)",
          f"- [lambda] cross-fit lambda* gain {gmean:+.5f} (SE {gse:.5f}) >= +0.0003: **{pf(c_lam)}**",
          f"- [cohort] cohort with >= 2% of events and |mean S_e - rate| >= 0.03: **{pf(c_coh)}**"
          + (f" ({', '.join(f'{t.cohort} {t.delta:+.4f} on {t.share:.1%}' for _, t in bad.iterrows())})" if c_coh else ""),
          f"- [S_e AUC] has-click AUC of S_e {se_auc:.4f} < 0.670: **{pf(c_auc)}**", "",
          ("**Verdict: something to build (see the PASS line); the expected cohort-offset recovery is ~+0.0003.**"
           if any_pass else
           f"**Verdict: between-event CONFIRMED at optimum for the shipped refit (lambda* gain {gmean:+.5f}, max "
           f"cohort |delta| {COH[COH.cohort != 'all events'].delta.abs().max():.4f}, S_e AUC {se_auc:.4f}). Stop "
           "between-event work.**"), "",
          f"Files: `{A.work}/b2_scan{stem}.tsv`, `b2_cohorts{stem}.tsv`, `b2_pairs{stem}.tsv`. Leak: val labels only; "
          "weights fit on the house train half, isotonic and lambda cross-fitted by event inside the test half; "
          "nothing written to kept.json or any CSV."]
    os.makedirs(os.path.dirname(A.out_md) or ".", exist_ok=True)
    open(A.out_md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nVERDICT B2: lambda {pf(c_lam)}, cohort {pf(c_coh)}, S_e AUC {pf(c_auc)} -> "
          f"{'BUILD' if any_pass else 'STOP (between-event at optimum)'}")
    print(f"wrote {A.out_md}; {(time.time() - T0) / 60:.1f} min")
