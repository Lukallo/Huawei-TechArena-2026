#!/usr/bin/env python3
"""L31 + L33: honest blend-weighting bake-off on the box's r7joint set, and the refit risk audit on the same fold cache.
Weights only (Caruana step counts over fixed val columns); no model fitting.

Run from the BOX repo root (reads adx/pool_rg/pool_r6_rg.{npz,json}, box/kept.json, data/train.npz, data/eval.npz):

  python tools/loop/mg_l31_blendbake.py [--fams r7joint|all|a,b,..] [--reps 20] [--inner-reps 4] [--steps 48,96,192]
         [--no-probit] [--no-honest] [--no-stable] [--write [--force-write] [--recipe ARM]] [--jobs 48] [--smoke]

Base = r6_rg pool columns (pool_r6_rg.json weights; --drop-pool REGEX removes some) + the kept families named by --fams
(default = the J8 r7joint set mg_l1b,k20r5lw6g,mg_l14_b0,l15_l1xm,l15_l14xm,rggen,rgxe; 'all' = every kept.json
family), loaded and rank-normalised exactly as box/gate.py (Box from mg_l18_kept_honest.py). Fixed weights = pool/kept w.

Folds = mg_gate_nested.py's: outer event halves rng = default_rng(seed) drawn sequentially (reps 0-1 = box/gate.py's
2x2), inner halves default_rng([seed, 7919, r, h]) applied inside the outer train half (--inner-reps x 2 per outer fold).
One Caruana PATH (house rule: add the column maximising the AUC of the running sum, first on ties) of max(--steps) steps
is fitted per (transform, column set, fold key); S-step weights are prefixes (bincount of path[:S]). Cache:
<work>/paths.npz, keyed by a fingerprint of the columns (a changed rgxe column invalidates it).

Arms, every one scored on the SAME outer test halves (--reps x 2), all selection inside the outer train half:
  fit<S>_<tf>_<cs>   Caruana fit on the outer train half, S steps
  bag<S>_<tf>_<cs>   mean step counts over the inner halves of THIS outer train half (never other reps)
  <fit|bag><S>_rank_all_shr<lam>   (1-lam) w/sum(w) + lam w_fixed/sum(w_fixed)
  tf = rank | probit (columns ndtri(rank/(n+1)) before Caruana); cs = all | honest (pool + --honest-cols) | stable
  (columns with >= --stab-min steps at --ref-steps in >= --stab-frac of the inner fits of that outer fold, rank/all paths;
  fit/bag refit over the survivors); fixed (pool/kept weights); swap (fixed with --swap-from's weight moved to --swap-to).
  Reference R = fit<ref>_rank_all = the current box/refit_write.py recipe applied the nested way.
Table: mean delta vs R and vs fixed, SE across reps, folds > 0. Pick: best mean among arms with mean - k SE > 0 vs R;
arms within --tie of the best go to bag before fit, then lower SE. All arms within +-flat of R -> "single refit is enough".

L33 riders: (1) optimism = (train-half AUC - test-half AUC) of R minus the same gap of fixed, per outer fold; in-sample
full-val refit vs fixed + held-out gain; (2) swap arm carry = (swap - fixed) / (R - fixed); (3) e_ts cross-fit: Caruana
<ref> fit on early val events (e_ts below the event median) scored on late, and the reverse, vs fixed on the same rows;
L1 drift of the two weight vectors vs the L1 between complementary random outer halves; (4) the L19 paired 30/70 row
bootstrap (as mg_l19_pick.py) of full-val refit vs fixed (and written file vs refit). Rule (written to --risk-md): ship
the single refit iff optimism <= 0.5 x held-out gain AND both cross-fit deltas >= +0.00005 AND drift <= 2x random AND
P(private < 0 | d = held-out gain) <= 0.05; else ship the bagged/shrunk file.

--write: fit the chosen recipe on FULL val (fit = one full-val path; bag = mean over --write-halves random event halves;
stable = survivors over those halves) and write --out-csv (rowid order of submission_r6_rg.csv, rank/(n+1) in (0,1)).
Chosen = --recipe, else the pick winner (unless it is R or all arms are flat), else, if L33 fails, the best bag/shrink
arm; otherwise nothing is written. --smoke: 2 reps, 1 inner rep, steps 24,48, 2 write halves, B 20, outputs under
<work>_smoke with _smoke names. CPU-parallel (fork pool, 1 BLAS thread per process).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import norm, rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg_l18_kept_honest import (EVAL_PRIVATE, EVAL_PUBLIC, Box, auc, caruana, load_row_weights,  # noqa: E402
                                nrm, wauc_cols)

R7JOINT = "mg_l1b,k20r5lw6g,mg_l14_b0,l15_l1xm,l15_l14xm,rggen,rgxe"

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--pool-json")
ap.add_argument("--train", default="data/train.npz")
ap.add_argument("--eval", default="data/eval.npz")
ap.add_argument("--kept", default="box/kept.json")
ap.add_argument("--fams", default="r7joint", help="r7joint | all | comma list of kept.json names")
ap.add_argument("--drop-pool", default="", help="comma list of regexes on pool column names to leave out")
ap.add_argument("--honest-cols", default="l15_l14xm,rggen,rgxe", help="kept names in the 'honest' set (pool always in)")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--inner-reps", type=int, default=4)
ap.add_argument("--steps", default="48,96,192")
ap.add_argument("--ref-steps", type=int, default=48)
ap.add_argument("--lams", default="0.25,0.5,0.75")
ap.add_argument("--stab-min", type=int, default=2)
ap.add_argument("--stab-frac", type=float, default=0.75)
ap.add_argument("--no-probit", action="store_true")
ap.add_argument("--no-honest", action="store_true")
ap.add_argument("--no-stable", action="store_true")
ap.add_argument("--swap-from", default="rglgb")
ap.add_argument("--swap-to", default="rgxe")
ap.add_argument("--write-halves", type=int, default=16)
ap.add_argument("--B", type=int, default=400)
ap.add_argument("--frac", type=float, default=0.3)
ap.add_argument("--pick-k", type=float, default=1.0)
ap.add_argument("--tie", type=float, default=1e-5)
ap.add_argument("--flat", type=float, default=3e-5)
ap.add_argument("--write", action="store_true")
ap.add_argument("--force-write", action="store_true", help="write the winner (or the bag fallback) even when flat")
ap.add_argument("--recipe", help="arm name from the table to write instead of the pick")
ap.add_argument("--out-csv", default="box_r7joint_bag.csv")
ap.add_argument("--refit-csv", default="box_r7joint_refit.csv")
ap.add_argument("--work", default="box/work/l31")
ap.add_argument("--out-md", default="box/l31_blendbake.md")
ap.add_argument("--risk-md", default="box/l33_refit_risk.md")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
ap.add_argument("--weights", help="B10: row-weight .npy (pool va_rowidx order): weighted AUC in every Caruana path, arm "
                "score, L33 rider and L19 bootstrap (default off = unchanged)")
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
if A.smoke:
    A.reps, A.inner_reps, A.steps, A.ref_steps, A.write_halves, A.B = 2, 1, "24,48", 48, 2, 20
    A.work = A.work.rstrip("/") + "_smoke"
    A.out_md = os.path.join(A.work, "l31_blendbake_smoke.md")
    A.risk_md = os.path.join(A.work, "l33_refit_risk_smoke.md")
    A.out_csv = os.path.join(A.work, "box_r7joint_bag_smoke.csv")
STEPS = sorted({int(s) for s in A.steps.split(",")})
assert A.ref_steps in STEPS, "--ref-steps must be one of --steps"
SMAX = max(STEPS)
LAMS = [float(x) for x in A.lams.split(",") if x]
os.makedirs(A.work, exist_ok=True)
T0 = time.time()

# ---------------------------------------------------------------- columns (as box/gate.py)
box = Box(A.pool, A.pool_json, train=A.train, eval_npz=A.eval)
Y, N = box.Y, box.N
NE = N // 10
WV = load_row_weights(A.weights, N) if A.weights else None


def wsub(ix):
    return None if WV is None else WV[ix]


if WV is not None:
    print(f"ROW-WEIGHTED AUC (B10): {A.weights}, mean {WV.mean():.4f}", flush=True)
kept_all = json.load(open(A.kept)) if os.path.exists(A.kept) else []
KD = {f["name"]: f for f in kept_all}
fams = list(KD) if A.fams == "all" else [s for s in (R7JOINT if A.fams == "r7joint" else A.fams).split(",") if s]
miss = [f for f in fams if f not in KD]
if miss:
    sys.exit(f"--fams names not in {A.kept}: {miss} (kept: {list(KD)})")
drops = [d for d in A.drop_pool.split(",") if d]
names, cols, wfix = [], [], []
for k, w in box.W.items():
    if any(re.search(d, k) for d in drops):
        continue
    names.append(k); cols.append(nrm(box.Z[f"va_{k}"])); wfix.append(float(w))
NPOOL = len(names)
for f in fams:
    names.append(f); cols.append(box.va_col(KD[f]["val"], KD[f]["val_rows"])); wfix.append(float(KD[f]["w"]))
M = len(names)
WFIX = np.array(wfix)
XR = np.column_stack(cols).astype(np.float32)
XP = ndtri(np.column_stack(cols) * N / (N + 1)).astype(np.float32)        # probit of rank/(n+1)
del cols
XT = {"rank": XR, "probit": XP}
ALL = tuple(range(M))
hon_names = [s for s in A.honest_cols.split(",") if s]
HON = tuple(i for i in range(M) if i < NPOOL or names[i] in hon_names)
WSWAP = None
if A.swap_from in names and A.swap_to in names:
    WSWAP = WFIX.copy(); WSWAP[names.index(A.swap_to)] += WSWAP[names.index(A.swap_from)]
    WSWAP[names.index(A.swap_from)] = 0.0
fixed_full = auc(XR.astype(np.float64) @ WFIX, Y, WV)
print(f"base: {M} columns = pool {names[:NPOOL]} + kept {names[NPOOL:]}; fixed-weight val {fixed_full:.5f} "
      f"(r7joint fixed was 0.81798); honest set {[names[i] for i in HON if i >= NPOOL]} + pool; "
      f"swap {A.swap_from}->{A.swap_to}: {'yes' if WSWAP is not None else 'n/a (names missing)'}", flush=True)
FP = hashlib.md5(XR.tobytes() + json.dumps([names, A.seed, A.reps, A.inner_reps, A.write_halves]).encode()
                 + (WV.tobytes() if WV is not None else b"")).hexdigest()

# ---------------------------------------------------------------- event masks (mg_gate_nested.py folds)
_rng = np.random.default_rng(A.seed)
HALVES = np.array([_rng.random(NE) < 0.5 for _ in range(A.reps)])
INNER = {}
for _r in range(A.reps):
    for _h in (0, 1):
        _g = np.random.default_rng([A.seed, 7919, _r, _h])
        INNER[(_r, _h)] = [_g.random(NE) < 0.5 for _ in range(A.inner_reps)]
ETS = np.load(A.train)["e_ts"][box.ev_of[::10]]
EARLY = np.zeros(NE, bool); EARLY[np.argsort(ETS, kind="stable")[: NE // 2]] = True
_wg = np.random.default_rng([A.seed, 31337])
WH = [_wg.random(NE) < 0.5 for _ in range(A.write_halves)]
FOLDS = [(r, h) for r in range(A.reps) for h in (0, 1)]
IK = {fo: [("i", fo[0], fo[1], i, g) for i in range(A.inner_reps) for g in (0, 1)] for fo in FOLDS}


def train_ev(mk):
    if mk[0] == "all":
        return np.ones(NE, bool)
    if mk[0] == "w":
        return WH[mk[1]]
    if mk[0] == "t":
        return EARLY if mk[1] == 0 else ~EARLY
    otr = HALVES[mk[1]] if mk[2] == 0 else ~HALVES[mk[1]]
    if mk[0] == "o":
        return otr
    ih = INNER[(mk[1], mk[2])][mk[3]]
    return otr & (ih if mk[4] == 0 else ~ih)


def rows(ev_mask):
    return np.flatnonzero(np.repeat(ev_mask, 10))


# ---------------------------------------------------------------- Caruana paths + cache
def caruana_path(Xs, yb, steps, w=None):
    """mg_gate_nested.caruana, recording the column picked at every step (prefix S -> the S-step weights).
    w: B10 row weights (weighted AUC)."""
    n, m = Xs.shape; n1 = int(yb.sum()); n0 = n - n1; c0 = n1 * (n1 + 1) / 2
    acc = np.zeros(n); path = np.zeros(steps, np.int16)
    for t in range(steps):
        if w is not None:
            a = wauc_cols(acc[:, None] + Xs, yb, w)
        else:
            R = rankdata(acc[:, None] + Xs, axis=0)
            a = (R[yb].sum(0) - c0) / (n1 * n0)
        j = int(np.argmax(a)); path[t] = j; acc += Xs[:, j]
    return path


def fit_task(task):
    tf, cs, mk = task
    itr = rows(train_ev(mk))
    return task, caruana_path(XT[tf][np.ix_(itr, list(cs))], Y[itr], SMAX, wsub(itr))


def kstr(task):
    tf, cs, mk = task
    return f"{tf}|{'.'.join(map(str, cs))}|{'_'.join(map(str, mk))}"


CACHE, CPATH = {}, os.path.join(A.work, "paths.npz")
if os.path.exists(CPATH):
    _c = np.load(CPATH, allow_pickle=False)
    if str(_c["fp"]) == FP and int(_c["smax"]) == SMAX:
        CACHE = {str(k): p for k, p in zip(_c["keys"], _c["paths"])}
        print(f"cache: {len(CACHE)} paths from {CPATH}", flush=True)
    else:
        print(f"cache {CPATH} is for other columns/folds/steps: ignored (will be overwritten)", flush=True)


def pmap(fn, items):
    if A.jobs > 1 and len(items) > 1:
        with mp.get_context("fork").Pool(min(A.jobs, len(items))) as P:
            yield from P.imap_unordered(fn, items, chunksize=1)
    else:
        yield from map(fn, items)


def run(tasks, label):
    todo = [t for t in dict.fromkeys(tasks) if kstr(t) not in CACHE]
    if not todo:
        return
    frac = {"all": 1.0, "o": 0.5, "t": 0.5, "w": 0.5, "i": 0.25}
    todo.sort(key=lambda t: -len(t[1]) * frac[t[2][0]])
    t0 = time.time(); n = len(todo); step = max(1, n // 20)
    print(f"[{label}] {n} Caruana paths x {SMAX} steps on {min(A.jobs, n)} processes", flush=True)
    for i, (t, p) in enumerate(pmap(fit_task, todo), 1):
        CACHE[kstr(t)] = p
        if i % step == 0 or i == n:
            el = time.time() - t0
            print(f"  {i}/{n}  {el / 60:.1f} min, ~{el / i * (n - i) / 60:.1f} min left", flush=True)
    ks = list(CACHE)
    np.savez(CPATH, fp=np.array(FP), smax=np.array(SMAX), keys=np.array(ks), paths=np.stack([CACHE[k] for k in ks]))


def path(tf, cs, mk):
    return CACHE[kstr((tf, tuple(cs), mk))]


def wvec(cs, p, S):
    w = np.zeros(M); np.add.at(w, np.asarray(cs)[p[:S]], 1.0)
    return w


def stable_of(paths_):
    C = np.array([wvec(ALL, p, A.ref_steps) for p in paths_])
    s = tuple(int(i) for i in np.flatnonzero((C >= A.stab_min).sum(0) >= math.ceil(A.stab_frac * len(paths_))))
    return s if s else ALL


def se_rep(D):
    m = np.asarray(D, float).reshape(A.reps, -1).mean(1)
    return float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else float("nan")


def ok_out(p):
    return os.path.realpath(p) != os.path.realpath(A.kept)


if __name__ == "__main__":
    COMBOS = [("rank", "all", ALL)]
    if not A.no_honest and HON != ALL:
        COMBOS.append(("rank", "honest", HON))
    if not A.no_probit:
        COMBOS.append(("probit", "all", ALL))
    OK = lambda fo: ("o",) + fo                                                 # noqa: E731

    # ---- phase 1: every path that does not depend on a selection
    tasks = []
    for tf, _, cs in COMBOS:
        for fo in FOLDS:
            tasks += [(tf, cs, OK(fo))] + [(tf, cs, ik) for ik in IK[fo]]
    tasks += [("rank", ALL, ("t", 0)), ("rank", ALL, ("t", 1)), ("rank", ALL, ("all",))]
    run(tasks, "phase 1: outer/inner paths per transform x column set, temporal, full val")
    if A.smoke:                                                              # path prefix == the house caruana counts
        ik = IK[FOLDS[0]][0]; itr = rows(train_ev(ik))
        ref = caruana(XR[itr].astype(np.float64), Y[itr], A.ref_steps, wsub(itr))
        assert np.array_equal(ref, wvec(ALL, path("rank", ALL, ik), A.ref_steps).astype(np.int64)), "path != caruana"
        print("smoke: path prefix equals mg_l18 caruana counts: OK", flush=True)

    # ---- phase 2: stability-selected column sets (selected inside each outer train half)
    SURV = {}
    if not A.no_stable:
        for fo in FOLDS:
            SURV[fo] = stable_of([path("rank", ALL, ik) for ik in IK[fo]])
        run([("rank", SURV[fo], mk) for fo in FOLDS for mk in [OK(fo)] + IK[fo]], "phase 2: stable column sets")

    # ---- arm weights per outer fold
    SPEC = {"fixed": dict(kind="fixed")}
    if WSWAP is not None:
        SPEC["swap"] = dict(kind="swap")

    def fold_arms(fo):
        W = {"fixed": ("rank", WFIX)}
        if WSWAP is not None:
            W["swap"] = ("rank", WSWAP)
        combos = list(COMBOS) + ([("rank", "stable", SURV[fo])] if SURV else [])
        for tf, csn, cs in combos:
            po = path(tf, cs, OK(fo)); pis = [path(tf, cs, ik) for ik in IK[fo]]
            for S in STEPS:
                for mode in ("fit", "bag"):
                    nm = f"{mode}{S}_{tf}_{csn}"
                    W[nm] = (tf, wvec(cs, po, S) if mode == "fit" else np.mean([wvec(cs, p, S) for p in pis], 0))
                    SPEC[nm] = dict(kind="caruana", tf=tf, cs=csn, mode=mode, S=S, lam=0.0)
        for S in STEPS:
            for mode in ("fit", "bag"):
                b = W[f"{mode}{S}_rank_all"][1]
                for lam in LAMS:
                    nm = f"{mode}{S}_rank_all_shr{lam:g}"
                    W[nm] = ("rank", (1 - lam) * b / b.sum() + lam * WFIX / WFIX.sum())
                    SPEC[nm] = dict(kind="caruana", tf="rank", cs="all", mode=mode, S=S, lam=lam)
        return W

    FOLD_W = {fo: fold_arms(fo) for fo in FOLDS}
    ARMS = list(FOLD_W[FOLDS[0]])
    REF = f"fit{A.ref_steps}_rank_all"

    def score_fold(fo):
        tr = train_ev(OK(fo)); itr, ite = rows(tr), rows(~tr)
        Xte = {tf: X[ite].astype(np.float64) for tf, X in XT.items()}
        Xtr = {tf: X[itr].astype(np.float64) for tf, X in XT.items()}
        return fo, {a: (auc(Xte[tf] @ w, Y[ite], wsub(ite)), auc(Xtr[tf] @ w, Y[itr], wsub(itr)))
                    for a, (tf, w) in FOLD_W[fo].items()}

    print(f"scoring {len(ARMS)} arms on {len(FOLDS)} outer folds ...", flush=True)
    SC = dict(pmap(score_fold, FOLDS))
    TE = {a: np.array([[SC[(r, h)][a][0] for h in (0, 1)] for r in range(A.reps)]) for a in ARMS}
    TR = {a: np.array([[SC[(r, h)][a][1] for h in (0, 1)] for r in range(A.reps)]) for a in ARMS}
    dR = {a: TE[a] - TE[REF] for a in ARMS}
    dF = {a: TE[a] - TE["fixed"] for a in ARMS}
    gapopt = {a: (TR[a] - TE[a]) - (TR["fixed"] - TE["fixed"]) for a in ARMS}
    st = lambda D: (float(D.mean()), se_rep(D), int((D > 0).sum()))          # noqa: E731

    # ---- pick
    cand = [a for a in ARMS if a != REF]
    elig = [a for a in cand if st(dR[a])[0] - A.pick_k * st(dR[a])[1] > 0]
    if elig:
        best = max(elig, key=lambda a: st(dR[a])[0])
        ties = [a for a in elig if st(dR[a])[0] >= st(dR[best])[0] - A.tie]
        winner = sorted(ties, key=lambda a: (not a.startswith("bag"), st(dR[a])[1], -st(dR[a])[0]))[0]
    else:
        winner = REF
    flat = all(abs(st(dR[a])[0]) <= A.flat for a in cand)
    bagish = [a for a in cand if a.startswith("bag") or "_shr" in a]
    fallback = max(bagish, key=lambda a: (st(dR[a])[0], -st(dR[a])[1])) if bagish else REF

    rows_out = []
    for a in ARMS:
        m, s, p = st(dR[a]); mf, sf, pf = st(dF[a])
        rows_out.append(dict(arm=a, d_vs_R=m, se_vs_R=s, pos_vs_R=p, d_vs_fixed=mf, se_vs_fixed=sf, pos_vs_fixed=pf,
                             test_auc=float(TE[a].mean()), optimism=float(gapopt[a].mean()),
                             mean_steps_nonzero=float(np.mean([(FOLD_W[fo][a][1] > 0).sum() for fo in FOLDS]))))
    TAB = pd.DataFrame(rows_out).sort_values("d_vs_R", ascending=False)
    stem = re.sub(r"\.md$", "", A.out_md)
    os.makedirs(os.path.dirname(A.out_md) or ".", exist_ok=True)
    TAB.to_csv(f"{stem}.tsv", sep="\t", index=False, float_format="%.6g")
    nF = len(FOLDS)
    L = [f"# L31 blend-recipe bake-off ({time.strftime('%Y-%m-%d %H:%M')}{', SMOKE' if A.smoke else ''}"
         f"{', ROW-WEIGHTED AUC (B10 --weights ' + A.weights + ')' if A.weights else ''})", "",
         f"Set: pool {names[:NPOOL]} + kept {names[NPOOL:]} ({M} columns); fixed-weight val {fixed_full:.5f}. "
         f"{A.reps} reps x 2 outer event halves (mg_gate_nested folds), {2 * A.inner_reps} inner halves per outer train "
         f"half, Caruana paths of {SMAX} steps. R = `{REF}` (box/refit_write.py recipe, nested).", "",
         "| arm | d vs R | SE | >0 | d vs fixed | SE | >0 | test AUC | optimism | nz cols |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, t in TAB.iterrows():
        L.append(f"| {t.arm}{' **(pick)**' if t.arm == winner else ''} | {t.d_vs_R:+.5f} | {t.se_vs_R:.5f} | "
                 f"{t.pos_vs_R}/{nF} | {t.d_vs_fixed:+.5f} | {t.se_vs_fixed:.5f} | {t.pos_vs_fixed}/{nF} | "
                 f"{t.test_auc:.5f} | {t.optimism:+.5f} | {t.mean_steps_nonzero:.1f} |")
    if SURV:
        freq = np.mean([[i in SURV[fo] for i in range(M)] for fo in FOLDS], 0)
        L += ["", "Stable-set survival share per column (outer folds): "
              + ", ".join(f"{names[i]} {freq[i]:.2f}" for i in range(M))]
    L += ["", f"Pick rule: best mean among arms with mean - {A.pick_k:g} SE > 0 vs R; ties (within {A.tie:g}) -> bag, "
          f"then lower SE. **Pick: `{winner}`**" + (f" ({st(dR[winner])[0]:+.5f} SE {st(dR[winner])[1]:.5f} vs R)"
                                                   if winner != REF else " (no arm beats R)") + ".",
          f"All arms within +-{A.flat:g} of R: {'YES -> single refit is enough' if flat else 'no'}. "
          f"Best bag/shrink arm (L33 fallback): `{fallback}` {st(dR[fallback])[0]:+.5f} SE {st(dR[fallback])[1]:.5f}.",
          "Caveat: the pick is the best of many arms on the same folds; its mean is optimistic by the arm-selection "
          "amount, so prefer arms whose lower bound clears R by a margin."]
    print("\n".join(L), flush=True)

    # ================================================================ L33 riders
    gain = st(dF[REF])
    opt = st(gapopt[REF])
    wR = wvec(ALL, path("rank", ALL, ("all",)), A.ref_steps)
    ins_R = auc(XR.astype(np.float64) @ wR, Y, WV)
    honest = fixed_full + gain[0]
    sw = st(dF["swap"]) if WSWAP is not None else (float("nan"),) * 3
    carry = sw[0] / gain[0] if gain[0] else float("nan")
    tcross, wt = [], []
    for d in (0, 1):
        w = wvec(ALL, path("rank", ALL, ("t", d)), A.ref_steps); wt.append(w / w.sum())
        ite = rows(~train_ev(("t", d)))
        Xte = XR[ite].astype(np.float64)
        tcross.append(auc(Xte @ w, Y[ite], wsub(ite)) - auc(Xte @ WFIX, Y[ite], wsub(ite)))
    drift = float(np.abs(wt[0] - wt[1]).sum())
    rnd = []
    for r in range(A.reps):
        a0 = wvec(ALL, path("rank", ALL, ("o", r, 0)), A.ref_steps); a1 = wvec(ALL, path("rank", ALL, ("o", r, 1)), A.ref_steps)
        rnd.append(np.abs(a0 / a0.sum() - a1 / a1.sum()).sum())
    rnd_d = float(np.mean(rnd)); dratio = drift / rnd_d if rnd_d else float("nan")

    # ---- (4) L19 paired bootstrap (rows at --frac; same masks for every file)
    BOOT = {"fixed": XR.astype(np.float64) @ WFIX, "refit": XR.astype(np.float64) @ wR}

    def boot_one(b):
        m = np.random.default_rng([A.seed, 555, b]).random(N) < A.frac
        return b, int(m.sum()), {f: (auc(s[m], Y[m], wsub(m)), auc(s[~m], Y[~m], wsub(~m))) for f, s in BOOT.items()}

    def l19(pairs):
        res = list(pmap(boot_one, list(range(A.B))))
        n30 = np.mean([x[1] for x in res]); n70 = N - n30
        fpub = math.sqrt(n30 / EVAL_PUBLIC) / math.sqrt(1 - A.frac)       # as mg_l19_pick.py
        fpri = math.sqrt(n70 / EVAL_PRIVATE) / math.sqrt(A.frac)
        out = {}
        for a, b in pairs:
            dp = np.array([x[2][a][0] - x[2][b][0] for x in res]); dq = np.array([x[2][a][1] - x[2][b][1] for x in res])
            out[(a, b)] = dict(full=auc(BOOT[a], Y, WV) - auc(BOOT[b], Y, WV), se_pub=float(dp.std(ddof=1)) * fpub,
                               se_pri=float(dq.std(ddof=1)) * fpri)
        return out

    print(f"L19 bootstrap refit vs fixed, B = {A.B} ...", flush=True)
    BS = l19([("refit", "fixed")])[("refit", "fixed")]
    p_neg = float(norm.cdf(-gain[0] / BS["se_pri"])) if BS["se_pri"] > 0 else float("nan")
    p_neg21 = float(norm.cdf(-0.00021 / BS["se_pri"])) if BS["se_pri"] > 0 else float("nan")
    c1 = opt[0] <= 0.5 * gain[0]
    c2 = min(tcross) >= 5e-5
    c3 = dratio <= 2.0
    c4 = p_neg <= 0.05
    l33_ok = bool(c1 and c2 and c3 and c4)
    R33 = [f"# L33 refit risk audit ({time.strftime('%Y-%m-%d %H:%M')}{', SMOKE' if A.smoke else ''})", "",
           f"Refit recipe R = `{REF}` (Caruana {A.ref_steps}, rank columns, all {M}); folds = L31's {nF} outer halves.", "",
           f"- (1) held-out gain R - fixed: {gain[0]:+.5f} SE {gain[1]:.5f} ({gain[2]}/{nF} > 0). Full-val in-sample: refit "
           f"{ins_R:.5f}, fixed {fixed_full:.5f} -> honest refit ~{honest:.5f}; in-sample air {ins_R - honest:+.5f} "
           "(quote the honest number, never the in-sample one).",
           f"  optimism (train-test gap of R minus that of fixed): {opt[0]:+.5f} SE {opt[1]:.5f}; rule <= 0.5 x gain "
           f"= {0.5 * gain[0]:+.5f}: {'PASS' if c1 else 'FAIL'}. Full-val refit weights: "
           + str({names[i]: int(w) for i, w in enumerate(wR) if w}),
           f"- (2) swap arm (fixed, {A.swap_from}'s weight moved to {A.swap_to}) - fixed: {sw[0]:+.5f} SE {sw[1]:.5f} "
           f"({sw[2]}/{nF}); carries {carry:.2f} of the refit gain ({'structural (>= 2/3)' if carry >= 2 / 3 else 'not mostly the swap'}).",
           f"- (3) e_ts cross-fit (Caruana {A.ref_steps} on one half of the day, fixed on the same rows): early->late "
           f"{tcross[0]:+.5f}, late->early {tcross[1]:+.5f}; rule both >= +0.00005: {'PASS' if c2 else 'FAIL'}. Weight L1 "
           f"drift early vs late {drift:.3f} vs complementary random halves {rnd_d:.3f} (x{dratio:.2f}); rule <= 2x: "
           f"{'PASS' if c3 else 'FAIL'}.",
           f"- (4) L19 paired bootstrap (B {A.B}, {A.frac:.0%} rows), full-val refit vs fixed: val d {BS['full']:+.5f}, SE_public "
           f"{BS['se_pub']:.5f}, SE_private {BS['se_pri']:.5f}; P(private < 0 | d = {gain[0]:+.5f}) {p_neg:.3f} "
           f"(at d = +0.00021: {p_neg21:.3f}); rule <= 0.05: {'PASS' if c4 else 'FAIL'}.", "",
           f"**Verdict: {'ship the single refit (box_r7joint_refit.csv)' if l33_ok else 'a check failed -> ship the L31 bagged/shrunk file'}**"
           f" (L31 pick `{winner}`, fallback `{fallback}`)."]
    print("\n".join(R33), flush=True)

    # ================================================================ write
    rec = A.recipe
    if rec is None:
        if winner != REF and (not flat or A.force_write):
            rec = winner
        elif not l33_ok or A.force_write:
            rec = fallback if fallback != REF else None
    if rec is not None and rec not in SPEC:
        sys.exit(f"--recipe {rec} is not an arm: {ARMS}")
    wnote = "nothing written: single refit is enough" if rec is None else f"recipe `{rec}`"
    if rec is not None and not A.write:
        wnote += " (not written: no --write)"
    if A.write and rec is not None:
        assert ok_out(A.out_csv)
        sp = SPEC[rec]
        if sp["kind"] == "fixed":
            tf, w = "rank", WFIX
        elif sp["kind"] == "swap":
            tf, w = "rank", WSWAP
        else:
            tf = sp["tf"]; cs = {"all": ALL, "honest": HON}.get(sp["cs"])
            if sp["cs"] == "stable":
                run([("rank", ALL, ("w", k)) for k in range(A.write_halves)], "write: stability halves")
                cs = stable_of([path("rank", ALL, ("w", k)) for k in range(A.write_halves)])
                print(f"  full-val stable set: {[names[i] for i in cs]}", flush=True)
            if sp["mode"] == "fit":
                run([(tf, cs, ("all",))], "write: full-val fit")
                w = wvec(cs, path(tf, cs, ("all",)), sp["S"])
            else:
                run([(tf, cs, ("w", k)) for k in range(A.write_halves)], f"write: bag over {A.write_halves} val halves")
                w = np.mean([wvec(cs, path(tf, cs, ("w", k)), sp["S"]) for k in range(A.write_halves)], 0)
            if sp["lam"]:
                w = (1 - sp["lam"]) * w / w.sum() + sp["lam"] * WFIX / WFIX.sum()
        print(f"  weights (share x100): { {names[i]: round(100 * float(x) / w.sum(), 1) for i, x in enumerate(w) if x} }",
              flush=True)
        BOOT["bag"] = XT[tf].astype(np.float64) @ w
        ins_w = auc(BOOT["bag"], Y, WV)
        P = box.pool_cols("ev")
        evc = [P[k][0] for k in names[:NPOOL]] + [box.ev_col(KD[f]["ev"], KD[f]["ev_rows"]) for f in names[NPOOL:]]
        E = np.column_stack(evc)
        if tf == "probit":
            E = ndtri(rankdata(E, axis=0) / (len(E) + 1))
        p_ev = E @ w
        box.write_csv(p_ev, A.out_csv)
        wnote += f" -> `{A.out_csv}` (full-val in-sample {ins_w:.5f}, NOT the expectation; nested d vs R " \
                 f"{st(dR[rec])[0]:+.5f} SE {st(dR[rec])[1]:.5f})"
        if os.path.exists(A.refit_csv):
            ref = pd.read_csv(A.refit_csv).set_index("rowid")["predicted_probability"].reindex(box.erid).values
            if np.isfinite(ref).all():
                rr = rankdata(ref)
                c_new = float(np.corrcoef(rr, rankdata(p_ev))[0, 1])
                c_mine = float(np.corrcoef(rr, rankdata(np.column_stack(evc) @ wR))[0, 1])
                wnote += f"; rank corr vs {A.refit_csv} {c_new:.5f} (this script's full-val R vs it: {c_mine:.5f}, " \
                         "~1.0 unless a column changed)"
        print(f"L19 bootstrap written file vs refit, B = {A.B} ...", flush=True)
        BB = l19([("bag", "refit")])[("bag", "refit")]
        wnote += f". Paired vs refit: val d {BB['full']:+.5f}, SE_public {BB['se_pub']:.5f}, SE_private {BB['se_pri']:.5f}"
    L += ["", f"Write: {wnote}.", "", "L33: " + R33[-1]]
    R33 += ["", f"Write step: {wnote}."]
    open(A.out_md, "w").write("\n".join(L) + "\n")
    open(A.risk_md, "w").write("\n".join(R33) + "\n")
    print(f"\nWrite: {wnote}.")
    print(f"VERDICT L31: pick {winner}{' (flat: single refit is enough)' if flat else ''}; "
          f"L33: {'single refit OK' if l33_ok else 'fall back to bagged/shrunk'}")
    print(f"wrote {A.out_md}, {stem}.tsv, {A.risk_md}, cache {CPATH}; {(time.time() - T0) / 60:.1f} min")
