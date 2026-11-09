#!/usr/bin/env python3
"""Lance S3 (bob, pre-registered 17:3x UTC 4 Nov): SLATE-FREE ITEM PRIOR via the IIA ratio + GENERATOR TEST.
Under one MNL draw per slate with a constant outside option, P(click i | S) / P(no click | S) = v_i for every slate S, so
  v_i = clicks_i / (events where i was shown and NOBODY clicked)        is identified without slate confounding,
while the usual popularity p_i = clicks_i / exposures_i depends on the slates i appears in.
GENERATOR TEST (the deliverable if the column fails): split events < cut by the USER's exposure group g (k-means K=20 on unit user
profiles = mean exposure-SVD(24) item factor of the user's impressions < cut, R58's construction); for each item i with enough data,
test whether the same ratio holds across groups: conditional on N_ig = clicks_ig + noclick_ig, clicks_ig ~ Binomial(N_ig, v_i/(1+v_i))
=> chi2_MNL = sum_g (c_ig - N_ig q_i)^2 / (N_ig q_i (1-q_i)), dof = G_i - 1, summed over items; chi2/dof ~ 1 under MNL+constant outside option.
The SAME statistic for the Bernoulli-invariant ratio (clicks_ig vs exposures_ig, q_i = clicks_i / exposures_i) is reported next to it:
whichever ratio is group-invariant tells which generator we have (MNL: chi2_MNL/dof ~ 1 << chi2_BER/dof; Bernoulli: the reverse).
COLUMNS at each cut c (labels strictly < c; C4 va / C6 d6 / C7 ev), EB-smoothed v_i = (clicks_i + m p) / (noclick_i + m), p = global ratio,
m chosen on the last training day's slate log-likelihood from {5, 20, 80, 320} (declared grid):
  bob_s3_logv  = log v_i of the row's item;   bob_s3_mnlp = log( v_i / (1 + sum_{j in slate} v_j) )  (MNL-implied click probability).
  POOL=adx/pool_rg/pool_r6_rg.npz D6ROWS=box/work/r170/box5_d6_rows.npy OUT=box/work/bob python box/bob_s3_iia.py
"""
import hashlib, os, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans
t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
OUT = os.environ.get("OUT", "box/work/bob"); os.makedirs(OUT, exist_ok=True)
T0, DAY = 1737331200, 86400; T = np.load("data/train.npz"); E = np.load("data/eval.npz"); P = np.load(os.environ["POOL"])
r_ev = T["r_ev"].astype(np.int64); r_i = T["r_item"].astype(np.int64); r_u = T["r_user"].astype(np.int64); r_y = T["r_click"].astype(bool)
ev_ts = T["e_ts"]; ev_u = T["e_user"].astype(np.int64); NI = int(max(r_i.max(), E["r_item"].max())) + 1; NU = int(max(ev_u.max(), E["e_user"].max())) + 1
ev_any = np.zeros(len(ev_ts), bool); np.logical_or.at(ev_any, r_ev, r_y)       # event has a click
MGRID = [5, 20, 80, 320]; NMIN = int(os.environ.get("NMIN", 20)); KS = [int(k) for k in os.environ.get("KS", "20,5").split(",")]   # cells need N_ig >= NMIN; group counts K (20 declared, 5 as the coarse check)
def counts(mask_rows):
    i = r_i[mask_rows]; y = r_y[mask_rows]; nc = ~ev_any[r_ev[mask_rows]]
    return np.bincount(i, weights=y, minlength=NI), np.bincount(i, weights=nc, minlength=NI), np.bincount(i, minlength=NI).astype(float)
def slate_ll(v, rows):
    ev = r_ev[rows].reshape(-1, 10); assert (ev == ev[:, :1]).all(); vi = v[r_i[rows]].reshape(-1, 10); y = r_y[rows].reshape(-1, 10)
    den = 1.0 + vi.sum(1); pc = vi / den[:, None]; p0 = 1.0 / den
    return float(np.sum(np.where(y, np.log(pc), 0.0)) + np.sum(np.log(p0[~y.any(1)])))
def at_cut(c, name, Z, rows):
    past = np.flatnonzero(ev_ts[r_ev] < c); assert ev_ts[r_ev[past]].max() < c
    cl, nc, ex = counts(past); p = cl.sum() / nc.sum()
    # m by held-out slate likelihood: fit on events < c - 1 day, score the last day's events (whole 10-row events)
    fitm = past[ev_ts[r_ev[past]] < c - DAY]; hold = past[ev_ts[r_ev[past]] >= c - DAY]; cl1, nc1, _ = counts(fitm); p1 = cl1.sum() / nc1.sum()
    lls = {m: slate_ll((cl1 + m * p1) / (nc1 + m), hold) for m in MGRID}; m = max(lls, key=lls.get)
    log(f"{name} cut {c}: past rows {len(past):,}, global ratio p = clicks/noclick-exposures {p:.5f} (pop = clicks/exposures {cl.sum() / ex.sum():.5f}); held-out slate LL by m {{{', '.join(f'{k}: {v:.1f}' for k, v in lls.items())}}} -> m = {m}")
    v = (cl + m * p) / (nc + m); pop = (cl + m * (cl.sum() / ex.sum())) / (ex + m)
    log(f"{name}: corr(log v, log pop) over items shown >= 50 times: {np.corrcoef(np.log(v[ex >= 50]), np.log(pop[ex >= 50]))[0, 1]:.4f}; items with no no-click exposure: {(nc == 0).sum()}")
    # ---- GENERATOR TEST on the past events: user exposure groups
    B = sp.csr_matrix((np.ones(len(past), np.float32), (r_u[past], r_i[past])), shape=(NU, NI)); B.data[:] = 1
    rr = np.asarray(B.sum(1)).ravel(); cc = np.asarray(B.sum(0)).ravel()
    Bn = sp.diags(1 / np.maximum(rr, 1) ** 0.5) @ B @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
    _, _, Vt = svds(Bn.astype(np.float64), k=24); IF = Vt.T
    prof = np.asarray(B @ IF); prof /= np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-12)
    def chi2(C, Nmat, label, K):
        tot_c = C.sum(1); tot_n = Nmat.sum(1); q = tot_c / np.maximum(tot_n, 1)
        use = (Nmat >= NMIN) & (q[:, None] > 0) & (q[:, None] < 1); items = (use.sum(1) >= 2) & (tot_c >= NMIN)
        if items.sum() == 0: log(f"{name} GENERATOR TEST K={K} {label}: no item has >= 2 groups with N_ig >= {NMIN}"); return np.nan
        U = use & items[:, None]; Eq = Nmat * q[:, None]; var = Nmat * q[:, None] * (1 - q[:, None])
        x2 = np.where(U, (C - Eq) ** 2 / np.maximum(var, 1e-12), 0.0).sum(); dof = (U.sum(1) - 1)[items].sum()
        # per-item dispersion quantiles (chi2_i / dof_i)
        xi = np.where(U, (C - Eq) ** 2 / np.maximum(var, 1e-12), 0.0).sum(1)[items] / np.maximum(U.sum(1)[items] - 1, 1)
        log(f"{name} GENERATOR TEST K={K} {label}: chi2/dof = {x2 / max(dof, 1):.3f} (items {items.sum()}, dof {dof}); per-item chi2_i/dof_i quantiles 25/50/75/90: {np.quantile(xi, [0.25, 0.5, 0.75, 0.9]).round(2).tolist()}")
        return x2 / max(dof, 1)
    for K in KS:
        g_u = KMeans(K, n_init=4, random_state=0).fit_predict(prof[rr > 0]); G = np.zeros(NU, np.int64) - 1; G[rr > 0] = g_u
        g = G[r_u[past]]; assert (g >= 0).all(); key = r_i[past] * K + g
        c_ig = np.bincount(key, weights=r_y[past], minlength=NI * K).reshape(NI, K); n0_ig = np.bincount(key, weights=~ev_any[r_ev[past]], minlength=NI * K).reshape(NI, K)
        e_ig = np.bincount(key, minlength=NI * K).reshape(NI, K).astype(float)
        rM = chi2(c_ig, c_ig + n0_ig, "MNL ratio  clicks : no-click exposures (IIA => ~1)", K)
        rB = chi2(c_ig, e_ig, "Bernoulli  clicks : exposures            (Bernoulli => ~1)", K)
        if np.isfinite(rM) and np.isfinite(rB): log(f"{name} GENERATOR TEST K={K} verdict: {'MNL-consistent (IIA ratio is the invariant one)' if rM < rB else 'Bernoulli/budget-consistent (plain CTR is the invariant one)'}; dispersion ratio MNL/BER = {rM / rB:.3f}")
    # ---- columns for the scored rows
    it = Z["r_item"][rows].astype(np.int64); ev = Z["r_ev"][rows].reshape(-1, 10); assert (ev == ev[:, :1]).all()
    vi = v[it].reshape(-1, 10); logv = np.log(vi); mnlp = np.log(vi / (1.0 + vi.sum(1, keepdims=True)))
    for tag, col in (("bob_s3_logv", logv), ("bob_s3_mnlp", mnlp)):
        pth = f"{OUT}/{tag}_{name}.npy"; np.save(pth, col.ravel().astype(np.float32)); log(f"  wrote {pth} {md5(pth)}")
    if "r_click" in Z.files and name != "ev":
        from sklearn.metrics import roc_auc_score as AUC
        y = Z["r_click"][rows].astype(int); hl = np.diff(Z["h_off"])[Z["r_ev"][rows]]; popc = np.log(pop[it])
        for tag, col in (("logv", logv.ravel()), ("mnlp", mnlp.ravel()), ("log pop (reference)", popc)):
            log(f"  {name} AUC {tag}: all {AUC(y, col):.5f}  cold(h_len<=2) {AUC(y[hl <= 2], col[hl <= 2]):.5f}  warm {AUC(y[hl > 2], col[hl > 2]):.5f}")
at_cut(T0 + 4 * DAY, "va", T, P["va_rowidx"].astype(np.int64))
if os.environ.get("D6ROWS"): at_cut(T0 + 6 * DAY, "d6", T, np.load(os.environ["D6ROWS"]).astype(np.int64))
# ev side: pool ev_rowid holds eval row-id STRINGS (box1 17:35 blocker 1); map them onto eval.npz's r_rowid order
_rid = E["r_rowid"].astype(str); _o = np.argsort(_rid); _pos = _o[np.searchsorted(_rid[_o], P["ev_rowid"].astype(str))]
assert (_rid[_pos] == P["ev_rowid"].astype(str)).all(), "pool ev_rowid not found in eval r_rowid"
at_cut(T0 + 7 * DAY, "ev", E, _pos.astype(np.int64))
