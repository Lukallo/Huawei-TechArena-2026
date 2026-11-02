"""loop-magpie B9 (QUEUE.md B9, BIGSTEP.md Round 3): joint MAP of users AND items on the unit ball in 8 dims under the exact
11-way MNL with an outside option, EXTENDED with the exposure-typicality hinge and the repeat bonus fitted jointly:

    z_ui = beta u.v + w1 ex_cos_ui + w2 relu(ex_cos_ui - t) + gamma rep_ui - c      (outside option: utility 0)

plus the slate-less warm-up clicks as beta u.v terms (A2's treatment). Our own fitter (built from mg_l2_mnl_box.py's
11-way MNL with an outside option and mg_l14_sph.py's sphere handling); nothing from feinmaster's code. The A2 recipe
(feinmaster FB2.3, from Nihal's notes only): beta 14, c 3.5, OUTER 2, 150 Nesterov steps per block, start V = the C4
sphfit cache (50,000 x 8 unit rows), score = cos(U_u, V_i), users without any pre-cutoff event or click -> 0.

Blocks per outer round: U (projected Nesterov/FISTA ascent on the unit ball, per-row step 1/L with the rigorous bound
L_u = beta^2 n_u, L_i = beta^2 n_i / 4, times LSCALE) -> scalars -> V (same) -> scalars. Scalars = (beta, w1, w2,
gamma, c) by damped Newton on the SLATE likelihood (concave: utility linear in them; the warm-up term is left out of
the scalar step because its slate normaliser is unknown, so it would push beta up without bound), t by a profile
search over ex_cos quantiles (relu is not twice differentiable in t). Arms:
  J   : w1 = w2 = gamma = 0, beta 14, c 3.5 fixed  (= A2; the reproduction target)
  S   : the full model, (beta, w1, w2, gamma, c, t) all fitted (spec)
  S14 : the full model with beta fixed at 14 (rider: the clean comparison with J at equal temperature)
Inputs per fit slate (fixed): ex_cos = the production r5b_expo recipe at the cutoff (rank-24 SVD of the row/col^0.5
normalised unique pre-cutoff impressions, factor 0 dropped, user profile = mean item factor over the user's pre-cutoff
impressions, which contain the slate itself); rep = the item is in the event's own click history (REPMODE=flag) or
log1p(count) (REPMODE=count). t starts at the TQ (0.4) quantile of ex_cos (the flat 40% of R5 fact 2, as B11).

  MODE=fit ARM=J|S|S14 : fit at C4 (val). Writes data/mg_b9_<arm>_cos_va.npy (+ _util_va.npy, diagnostic utility without
                         c), data/mg_b9_Rva.npy (= pool va_rowidx), box/work/b9/<arm>_{U,V}.npy + <arm>.json. Arm J
                         prints REPRO_OK / REPRO_MISMATCH (within-AUC 0.7891 +- 0.001 and within Spearman >= 0.99 vs
                         feinmaster's fm_joint_b14_va.npy) and writes box/work/b9/repro.json; arms S / S14 refuse to run
                         unless that file says OK (NOREPRO=1 overrides; SMOKE skips).
  MODE=gate            : the a2 set on box2's JOB-feinmaster-2 files ($FM2/S_va.npy, $FM2/a2parts/{a1terms,j14cen}_va.npy):
                         A = S + R + 0.105 J. (a) cross-fit residual of cen(arm cos) over A (g on 3 house folds, read on
                         the 4th), net of the +0.00004 artefact; (b) arm REPLACING J in the one-column form S + R + g cen;
                         controls: our J re-added over A, a Gaussian noise column, and REPRO_GATE = fm J over S + R (box2
                         read +0.00026). VERDICT B9 line + box/work/b9/verdict.json.
  MODE=final ARM=X     : fit at C7 (all train events, warm-up from train and eval histories before C7, ex_cos basis with
                         the eval slates as label-free impressions, as production) -> data/mg_b9_struct_ev.npy (eval.npz
                         row order), data/mg_b9_struct_va.npy (= the arm's val cos) + mg_b9_struct_Rva.npy, and on a PASS
                         verdict box2_r7joint_a2b9.csv (the passing form, ev_rowid order; not uploaded).
  SMOKE=1              : SMOKE_U pool users only (their pre-cutoff slates and warm-up clicks), NSTEP 20, OUTER 1, plus
                         GRADCHECK (analytic U / V / scalar gradients and the scalar Hessian vs torch autograd and central
                         finite differences, float64) and EXCOS_MATCH (our basis + profile vs r5b_expo.exposure_feats on
                         the smoke pool events). Outputs get _smoke and hold NaN off the subset.
  env: DATA_DIR, POOL, WORK, FM2, SPHV, A2REF, A2RVA, MODE, ARM, SMOKE, SMOKE_U, BETA, C0, OUTER, NSTEP, LSCALE, UINIT
       (clickmean|zero), TQ, NEWT, REPMODE, HMATCH (minute|ui|drop), NT, CH, NOREPRO
Leak: a fit at cutoff c reads slates (impressions + labels) with e_ts < c and history entries with h_ts < c only
(asserted); the val fit contains no pool event (asserted) and pool rows are all >= C4; the final fit contains no eval
event (asserted, eval e_ts >= C7) and reads no eval label; eval slates enter only the label-free SVD basis of ex_cos.
Warm-up keys (user, item, minute) with h_ts in [T0, c) that match a labelled pre-c slate click are dropped (they are
already in the MNL). Val labels are read only for the report lines and the gate.
"""
import json
import os
import sys
import time

E = os.environ.get
NT = int(E("NT", 16))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(NT))
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import svds  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import torch  # noqa: E402

D = E("DATA_DIR", "data"); T0, DAY = 1737331200, 86400; C4, C7 = T0 + 4 * DAY, T0 + 7 * DAY
assert C4 == 1737676800
MODE = E("MODE", "fit"); assert MODE in ("fit", "gate", "final"), MODE
ARM = E("ARM", "J"); assert ARM in ("J", "S", "S14"), ARM
SMOKE = int(E("SMOKE", 0)); SMOKE_U = int(E("SMOKE_U", 3000))
BETA0 = float(E("BETA", 14)); CC0 = float(E("C0", 3.5))
OUTER = int(E("OUTER", 1 if SMOKE else 2)); NSTEP = int(E("NSTEP", 20 if SMOKE else 150))
LSCALE = float(E("LSCALE", 1.0)); UINIT = E("UINIT", "clickmean"); assert UINIT in ("clickmean", "zero")
TQ = float(E("TQ", 0.4)); NEWT = int(E("NEWT", 4)); REPMODE = E("REPMODE", "flag"); assert REPMODE in ("flag", "count")
HMATCH = E("HMATCH", "minute"); assert HMATCH in ("minute", "ui", "drop")
CH = int(E("CH", 131072)); NOREPRO = int(E("NOREPRO", 0))
POOL = E("POOL", "adx/pool_rg/pool_r6_rg.npz"); WORK = E("WORK", "box/work/b9"); FM2 = E("FM2", "../fm2")
SPHV = E("SPHV", f"{D}/sphfit_c{C4}_k24_lw.npy")
A2REF = E("A2REF", f"{D}/fm_joint_b14_va.npy"); A2RVA = E("A2RVA", f"{D}/fm_pool_rva.npy")
SFX = "_smoke" if SMOKE else ""
NU, NI, K8 = 54456, 50000, 8
TH = ("beta", "w1", "w2", "gamma", "c")
FREE = {"J": (), "S": (0, 1, 2, 3, 4), "S14": (1, 2, 3, 4)}
torch.set_num_threads(NT)
os.makedirs(WORK, exist_ok=True)
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:6.0f}s]", *a, flush=True)


log(f"MODE {MODE} ARM {ARM} SMOKE {SMOKE} | BETA {BETA0} C0 {CC0} OUTER {OUTER} NSTEP {NSTEP} LSCALE {LSCALE} UINIT {UINIT} "
    f"TQ {TQ} NEWT {NEWT} REPMODE {REPMODE} HMATCH {HMATCH} NT {NT}")


# ---------------------------------------------------------------- shared helpers
def within_auc(s, yy):
    S = s.reshape(-1, 10); Y = yy.reshape(-1, 10); has = Y.sum(1) == 1
    S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
    return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)


def within_spearman(a, b):
    Ar = rankdata(a.reshape(-1, 10), axis=1); Br = rankdata(b.reshape(-1, 10), axis=1)
    Ar -= Ar.mean(1, keepdims=True); Br -= Br.mean(1, keepdims=True)
    den = np.sqrt((Ar * Ar).sum(1) * (Br * Br).sum(1)); ok = den > 0
    return float(((Ar * Br).sum(1)[ok] / den[ok]).mean())


def cen(x):
    """feinmaster's cen definition: centred within each event (10 consecutive rows), divided by its sd over all rows."""
    M = x.reshape(-1, 10).astype(np.float64); M = M - M.mean(1, keepdims=True)
    return (M / M.std()).ravel()


def unit(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


# ================================================================ gate (needs no train arrays beyond r_ev)
if MODE == "gate":
    P = np.load(POOL); y = P["y_va"].astype(int); vri = P["va_rowidx"].astype(np.int64)
    ev_of = np.load(f"{D}/train.npz")["r_ev"][vri]
    assert (ev_of.reshape(-1, 10) == ev_of[::10, None]).all(), "pool rows are not 10-row event blocks"
    fold = (ev_of.astype(np.int64) * np.int64(2654435761) % 2**32) % 4      # box/gate.py's house folds
    a2p = f"{FM2}/a2parts"
    assert np.array_equal(np.load(f"{a2p}/va_rowidx.npy"), vri), "a2parts va_rowidx != pool va_rowidx"
    S0 = np.load(f"{FM2}/S_va.npy"); R = np.load(f"{a2p}/a1terms_va.npy"); Jfm = np.load(f"{a2p}/j14cen_va.npy")
    assert len(S0) == len(R) == len(Jfm) == len(y) == 479090
    A = S0 + R + 0.105 * Jfm; B = S0 + R
    log(f"a2 set: S {roc_auc_score(y, S0):.5f}  S+R {roc_auc_score(y, B):.5f}  A = S+R+0.105J {roc_auc_score(y, A):.5f} "
        f"(box2 JOB-feinmaster-2: 0.81830 / 0.81856)")
    rows = np.load(f"{D}/mg_b9_Rva.npy"); assert np.array_equal(rows, vri), "mg_b9_Rva != pool va_rowidx"
    cols = {}
    for a in ("J", "S", "S14"):
        f = f"{D}/mg_b9_{a}_cos_va.npy"
        if os.path.exists(f):
            v = np.load(f); assert v.shape == (479090,) and np.isfinite(v).all(), f
            cols[a] = cen(v)
            log(f"arm {a}: AUC {roc_auc_score(y, v):.5f} within {within_auc(v, y):.4f} | within Spearman vs refit S "
                f"{within_spearman(v, S0):.4f} vs fm J {within_spearman(v, Jfm):.4f}")
    assert "J" in cols, "arm J missing (run MODE=fit ARM=J first)"
    for a in cols:
        if a != "J":
            log(f"within Spearman {a} vs J (ours) {within_spearman(cols[a], cols['J']):.4f}")
    noise = np.random.default_rng(0).standard_normal(len(y))
    grid = np.round(np.arange(0, 0.3001, 0.005), 3)

    def auc_te(p, k):
        return roc_auc_score(y[fold == k], p[fold == k])

    def gfit(base, col, k):
        tr = fold != k
        return float(max(grid, key=lambda g: roc_auc_score(y[tr], base[tr] + g * col[tr])))

    def resid(base, col):
        d, gs = [], []
        for k in range(4):
            g = gfit(base, col, k); gs.append(g); d.append(auc_te(base + g * col, k) - auc_te(base, k))
        return np.array(d), gs

    def replace(col):
        d, gs = [], []
        for k in range(4):
            gc = gfit(B, col, k); gj = gfit(B, Jfm, k); gs.append((gc, gj))
            d.append(auc_te(B + gc * col, k) - auc_te(B + gj * Jfm, k))
        return np.array(d), gs

    def fmt(d):
        return f"mean {d.mean():+.5f} folds {np.round(d, 5).tolist()} ({int((d > 0).sum())}/4)"

    dj, gj = resid(B, Jfm)
    rg = abs(dj.mean() - 0.00026) <= 0.00004
    log(f"REPRO_GATE fm J over S+R: {fmt(dj)} g {gj} vs box2 +0.00026 [34 22 25 23]e-5 -> {'OK' if rg else 'MISMATCH'}")
    dn, gn = resid(A, noise); log(f"(c) noise over A: {fmt(dn)} g {gn}")
    res = {}
    for a, col in cols.items():
        da, ga = resid(A, col); db, gb = replace(col)
        net = da - 0.00004
        pa = bool(net.mean() >= 0.00010 and (da > 0.00004).all())
        pb = bool(db.mean() >= 0.00005 and (db > 0).sum() >= 3)
        dead = bool(net.mean() < 0.00005 and db.mean() <= 0)
        res[a] = dict(a=da.tolist(), a_net=float(net.mean()), ga=ga, b=db.tolist(), b_mean=float(db.mean()),
                      gb=gb, pass_a=pa, pass_b=pb, dead=dead)
        tag = "(control: our J re-added over A)" if a == "J" else ""
        log(f"(a) {a} residual over A: {fmt(da)} net of +0.00004: {net.mean():+.5f} g {ga} -> {'PASS' if pa else 'no'} {tag}")
        log(f"(b) {a} replacing J: {fmt(db)} g (arm, J) {gb} -> {'PASS' if pb else 'no'}")
    if "J" in res and any(a in res for a in ("S", "S14")):
        for a in ("S", "S14"):
            if a in res:
                dd = np.array(res[a]["a"]) - np.array(res["J"]["a"])
                log(f"(a) {a} minus our-J control, per fold: {fmt(dd)} (diagnostic: the exposure/repeat part alone)")
    best = None
    for a in ("S", "S14"):
        if a not in res:
            continue
        r = res[a]
        for form, ok, val in (("b", r["pass_b"], r["b_mean"]), ("a", r["pass_a"], r["a_net"])):
            if ok and (best is None or val > best[2]):
                best = (a, form, val)
    if best:
        a, form, _ = best
        r = res[a]; g = float(np.mean([x[0] for x in r["gb"]]) if form == "b" else np.mean(r["ga"]))
        verdict = dict(verdict="PASS", arm=a, form=form, g=g, res=res)
        base = B if form == "b" else A
        os.makedirs(f"{FM2}/c", exist_ok=True)
        np.save(f"{FM2}/c/b9_{a}_{form}_va.npy", base + g * cols[a]); np.save(f"{FM2}/c/rows_va.npy", vri)
        log(f"candidate val column {FM2}/c/b9_{a}_{form}_va.npy (g {g:.3f}, in-sample AUC {roc_auc_score(y, base + g * cols[a]):.5f})")
        msg = f"PASS arm {a} form ({form}) g {g:.3f} -> final fit at C7 (MODE=final ARM={a})"
    elif all(res[a]["dead"] for a in ("S", "S14") if a in res):
        verdict = dict(verdict="DEAD", res=res); msg = "DEAD ((a) net < +0.00005 and (b) <= 0 for every arm)"
    else:
        verdict = dict(verdict="FAIL", res=res); msg = "FAIL (between the bars: no final; report the lines)"
    if not rg:
        msg += " [REPRO_GATE MISMATCH: harness differs from box2's (c), read with care]"
    json.dump(verdict, open(f"{WORK}/verdict.json", "w"), indent=1)
    print(f"VERDICT B9: {msg}", flush=True)
    sys.exit(0)


# ================================================================ data (fit / final)
z = np.load(f"{D}/train.npz")
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["h_off"], z["h_item"], z["h_ts"]
nEt, nRt = len(e_user), len(r_ev)
assert e_ts.max() < C7
if MODE == "final":     # as mg_l2_mnl_box.py MODE=final: eval appended, dummy labels 0, never inside the MNL (e_ts >= C7)
    ev = np.load(f"{D}/eval.npz", allow_pickle=False)
    assert ev["e_ts"].min() >= C7
    nHt = len(h_item); ev_rowid_npz = ev["r_rowid"]; ev_rev = ev["r_ev"].astype(np.int64)
    r_ev = np.concatenate([r_ev, ev_rev + nEt]); r_user = np.concatenate([r_user, ev["r_user"]])
    r_item = np.concatenate([r_item, ev["r_item"]]); r_click = np.concatenate([r_click, np.zeros(len(ev_rev), r_click.dtype)])
    e_user = np.concatenate([e_user, ev["e_user"]]); e_ts = np.concatenate([e_ts, ev["e_ts"]])
    h_off = np.concatenate([h_off[:-1], ev["h_off"] + nHt]); h_item = np.concatenate([h_item, ev["h_item"]])
    h_ts = np.concatenate([h_ts, ev["h_ts"]])
nE_all = len(e_user)
ev_of_h = np.repeat(np.arange(nE_all), np.diff(h_off)).astype(np.int64); hu = e_user[ev_of_h].astype(np.int64)
ord_ev = np.argsort(r_ev, kind="stable"); ev_rows = ord_ev.reshape(-1, 10)
assert len(h_off) == nE_all + 1 and len(ev_of_h) == len(h_item) == len(h_ts)
assert ev_rows.shape == (nE_all, 10) and (r_ev[ev_rows] == np.arange(nE_all)[:, None]).all()
assert (e_user[r_ev] == r_user).all() and r_item.max() < NI and h_item.max() < NI and e_user.max() < NU
hpre_ev = int((h_ts >= e_ts[ev_of_h]).sum())
log(f"events {nE_all} (train {nEt}), rows {len(r_ev)}, history entries {len(h_ts)}; entries not before their own event: {hpre_ev}")

P = np.load(POOL); y = P["y_va"].astype(np.int8); vri = P["va_rowidx"].astype(np.int64)
assert len(vri) == 479090
pev = r_ev[vri[::10]]
assert (r_ev[vri].reshape(-1, 10) == pev[:, None]).all() and len(np.unique(pev)) == len(pev)
assert (r_click[vri] == y).all() and e_ts[pev].min() >= C4


# ---------------------------------------------------------------- exposure (r5b_expo recipe)
def expo_basis(svd_u, svd_i, prof_u, prof_i, k=24, pw=0.5):
    """r5b_expo.exposure_feats' SVD (unique pairs, row/col^pw, svds random_state 0, sorted, unit rows) on (svd_u, svd_i);
    profile sums Pb / counts nb over (prof_u, prof_i)."""
    key = np.unique(svd_u.astype(np.int64) * NI + svd_i); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(cc, 1) ** pw)
    _, s, Vt = svds(Mn.astype(np.float64), k=k, random_state=0)
    o = np.argsort(-s); Fi = unit(Vt[o].T * np.sqrt(s[o])).astype(np.float32)
    pu = prof_u.astype(np.int64); nb = np.bincount(pu, minlength=NU).astype(np.float32)
    Fp = Fi[prof_i]
    Pb = np.stack([np.bincount(pu, weights=Fp[:, j], minlength=NU) for j in range(k)], 1).astype(np.float32)
    return Fi, Pb, nb


def ex_cos_of(eu, fi):
    return ((eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)).astype(np.float32)


# ---------------------------------------------------------------- the fit data at cutoff `cut`
def build(cut, users=None):
    pre = np.where(e_ts < cut)[0]
    assert (e_ts[pre] < cut).all() and pre.max() < nEt, "a fit slate is not a pre-cutoff train slate"
    if cut <= C4:
        assert not np.isin(pre, pev).any(), "a pool event inside the val fit"
    base_rows = ev_rows[pre].ravel()                                  # every pre-cutoff impression (label never read)
    if users is not None:
        pre = pre[np.isin(e_user[pre], users)]
    rows = ev_rows[pre]; clk = r_click[rows].astype(np.int64)
    assert (clk.sum(1) <= 1).all(), "slate with more than one click"
    yS = np.where(clk.sum(1) > 0, clk.argmax(1), 10)
    # ex_cos: basis on the pre-cutoff impressions (+ the eval slates as label-free impressions in final mode), profile =
    # the user's pre-cutoff impressions (each fit slate is itself among them)
    if MODE == "final":
        ext = np.arange(nRt, len(r_ev)); su = np.r_[r_user[base_rows], r_user[ext]]; si = np.r_[r_item[base_rows], r_item[ext]]
    else:
        su, si = r_user[base_rows], r_item[base_rows]
    Fi, Pb, nb = expo_basis(su, si, r_user[base_rows], r_item[base_rows])
    uS = e_user[pre].astype(np.int64)
    eu = Pb[uS] / np.maximum(nb[uS], 1)[:, None]
    x = ex_cos_of(np.repeat(eu, 10, 0), Fi[r_item[rows].ravel()]).reshape(-1, 10)
    # rep: the item is in the event's own click history (h_ts < the event and < cut)
    mev = np.zeros(nE_all, bool); mev[pre] = True
    hk = mev[ev_of_h] & (h_ts < cut) & (h_ts < e_ts[ev_of_h])
    assert (h_ts[hk] < cut).all()
    code = ev_of_h[hk] * NI + h_item[hk]
    uc, cn = np.unique(code, return_counts=True)
    rc = r_ev[rows].astype(np.int64) * NI + r_item[rows]
    j = np.searchsorted(uc, rc); j = np.minimum(j, max(len(uc) - 1, 0))
    hit = (uc[j] == rc) if len(uc) else np.zeros(rc.shape, bool)
    rep = np.where(hit, (1.0 if REPMODE == "flag" else np.log1p(cn[j])), 0.0).astype(np.float32)
    # warm-up clicks: history entries with h_ts < cut, unique (user, item, minute); those in [T0, cut) that match a
    # labelled pre-cut slate click are dropped (already in the MNL)
    wk = h_ts < cut
    if users is not None:
        wk &= np.isin(hu, users)
    assert (h_ts[wk] < cut).all()
    mmin = int(min(h_ts.min(), e_ts.min()) // 60); MW = np.int64(int(max(h_ts.max(), e_ts.max()) // 60) - mmin + 1)
    pair = hu[wk] * NI + h_item[wk]; mn = h_ts[wk].astype(np.int64) // 60 - mmin
    key = np.unique(pair * MW + mn); kp, km = key // MW, key % MW
    post = (km + mmin) * 60 >= T0
    cr = ev_rows[np.where(e_ts < cut)[0]].ravel(); cr = cr[r_click[cr] == 1]
    cpair = r_user[cr].astype(np.int64) * NI + r_item[cr]
    if HMATCH == "minute":
        match = np.isin(key, cpair * MW + (e_ts[r_ev[cr]].astype(np.int64) // 60 - mmin))
    elif HMATCH == "ui":
        match = np.isin(kp, cpair)
    else:
        match = np.ones(len(key), bool)
    drop = post & match
    log(f"warm-up keys {len(key)}: pre-T0 {int((~post).sum())}, [T0, cut) {int(post.sum())} of which matched to labelled "
        f"slate clicks {int((post & match).sum())} ({100 * (post & match).sum() / max(post.sum(), 1):.3f}%), kept unmatched "
        f"{int((post & ~match).sum())}")
    if post.sum() and (post & ~match).sum() > 0.01 * post.sum() and HMATCH != "drop":
        log("WARN warm-up: > 1% of [T0, cut) history clicks unmatched (timestamp keying?); try HMATCH=ui")
    kp = kp[~drop]
    wu, wi = kp // NI, kp % NI
    t = float(np.quantile(x, TQ))
    log(f"build cut {cut}: slates {len(pre)} (no-click {np.mean(yS == 10):.3f}), rows {rows.size}, warm-up clicks {len(wu)}, "
        f"rep rows {int((rep > 0).sum())} (CTR on rep rows {clk.ravel()[rep.ravel() > 0].mean() if (rep > 0).any() else 0:.3f}); "
        f"ex_cos q10/40/90 {np.quantile(x, [0.1, 0.4, 0.9]).round(3).tolist()}, t0 {t:.3f}")
    T = lambda a, dt=torch.int64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)
    S = dict(u=T(uS), it=T(r_item[rows].astype(np.int64)), y=T(yS), x=T(x, torch.float32), r=T(rep, torch.float32),
             wu=T(wu), wi=T(wi), t0=t, xq=np.quantile(x, np.arange(0.1, 0.91, 0.1)), pre=pre, Fi=Fi, Pb=Pb, nb=nb)
    return S


# ---------------------------------------------------------------- likelihood pieces
def offset(S, th, t, dt=torch.float32):
    _, w1, w2, gam, _ = th
    return (w1 * S["x"] + w2 * torch.relu(S["x"] - t) + gam * S["r"]).to(dt)


def slate_grad(S, U, V, th, t, which, off=None, dt=torch.float32):
    """log-likelihood (slates + warm-up) and its gradient w.r.t. U (which='U') or V (which='V'), manual formulas:
    dLL/du = beta sum_j (y_j - p_j) v_j ; dLL/dv_j = beta (y_j - p_j) u ; warm-up: + beta v / + beta u."""
    beta, c = float(th[0]), float(th[4])
    off = offset(S, th, t, dt) if off is None else off
    G = torch.zeros_like(U if which == "U" else V); ll = 0.0
    n = len(S["u"])
    for a in range(0, n, CH):
        b = min(a + CH, n); u = S["u"][a:b]; it = S["it"][a:b]; Uu = U[u]; Vi = V[it]
        zz = torch.cat([beta * (Uu[:, None, :] * Vi).sum(-1) + off[a:b] - c, torch.zeros(b - a, 1, dtype=dt)], 1)
        lse = torch.logsumexp(zz, 1); yy = S["y"][a:b]
        ll += float((zz.gather(1, yy[:, None])[:, 0] - lse).double().sum())
        Rr = -torch.exp(zz - lse[:, None]); Rr[torch.arange(b - a), yy] += 1.0; R10 = Rr[:, :10]
        if which == "U":
            G.index_add_(0, u, beta * (R10[:, :, None] * Vi).sum(1))
        else:
            G.index_add_(0, it.reshape(-1), (beta * R10.reshape(-1, 1)) * Uu.repeat_interleave(10, 0))
    if len(S["wu"]):
        Uw = U[S["wu"]]; Vw = V[S["wi"]]
        ll += float(beta * (Uw * Vw).sum().double())
        if which == "U":
            G.index_add_(0, S["wu"], beta * Vw)
        else:
            G.index_add_(0, S["wi"], beta * Uw)
    return ll, G


def proj(X):
    n = X.norm(dim=1, keepdim=True)
    return torch.where(n > 1, X / n.clamp_min(1e-12), X)


def block(S, U, V, th, t, which):
    """projected Nesterov (FISTA) ascent of the concave block objective on the unit ball, per-row step 1/L."""
    beta = float(th[0]); off = offset(S, th, t)
    if which == "U":
        n = torch.bincount(S["u"], minlength=NU).double(); L = beta ** 2 * n.clamp_min(1) * LSCALE; X0 = U
    else:
        n = torch.bincount(S["it"].reshape(-1), minlength=NI).double(); L = beta ** 2 * n.clamp_min(1) / 4 * LSCALE; X0 = V
    L = L.float()[:, None]
    X = X0.clone(); Y = X0.clone(); ll0 = None
    for k in range(1, NSTEP + 1):
        ll, G = slate_grad(S, Y if which == "U" else U, V if which == "U" else Y, th, t, which, off)
        ll0 = ll if ll0 is None else ll0
        Xn = proj(Y + G / L)
        Y = Xn + ((k - 1) / (k + 2)) * (Xn - X); X = Xn
    llf, _ = slate_grad(S, X if which == "U" else U, V if which == "U" else X, th, t, which, off)
    log(f"  block {which}: LL {ll0:.1f} -> {llf:.1f} ({NSTEP} steps), mean |{which}| {float(X.norm(dim=1).mean()):.3f}")
    return X


def theta_stats(S, Ad, th, t, need_h=True):
    """slate log-likelihood, gradient and Hessian in (beta, w1, w2, gamma, c) given A = u.v per row (float64).
    features per item f = (a, x, relu(x - t), r, -1); outside option f = 0."""
    th = [float(v) for v in th]
    g = torch.zeros(5, dtype=torch.float64); H = torch.zeros(5, 5, dtype=torch.float64); ll = 0.0
    n = len(S["u"])
    for a in range(0, n, CH):
        b = min(a + CH, n); x = S["x"][a:b].double()
        F = torch.stack([Ad[a:b], x, torch.relu(x - t), S["r"][a:b].double(), -torch.ones_like(x)], -1)   # (B,10,5)
        zi = (F * torch.tensor(th, dtype=torch.float64)).sum(-1)
        zz = torch.cat([zi, torch.zeros(b - a, 1, dtype=torch.float64)], 1); lse = torch.logsumexp(zz, 1)
        yy = S["y"][a:b]; ll += float((zz.gather(1, yy[:, None])[:, 0] - lse).sum())
        p = torch.exp(zi - lse[:, None])                                                                  # (B,10)
        m = (p[:, :, None] * F).sum(1)                                                                    # (B,5)
        Fy = torch.cat([F, torch.zeros(b - a, 1, 5, dtype=torch.float64)], 1)[torch.arange(b - a), yy]     # (B,5)
        g += (Fy - m).sum(0)
        if need_h:
            H -= torch.einsum("bj,bjk,bjl->kl", p, F, F) - m.T @ m
    return ll, g, H


def newton(S, Ad, th, t, free, iters):
    th = np.array(th, np.float64); fr = list(free)
    ll, g, H = theta_stats(S, Ad, th, t)
    for _ in range(iters):
        gF = g.numpy()[fr]; HF = H.numpy()[np.ix_(fr, fr)]
        step = np.linalg.solve(-HF + 1e-9 * np.eye(len(fr)), gF)
        lam = 1.0
        for _h in range(20):
            tn = th.copy(); tn[fr] = th[fr] + lam * step; tn[0] = np.clip(tn[0], 1.0, 60.0)
            lln, gn, Hn = theta_stats(S, Ad, tn, t)
            if lln >= ll - 1e-9:
                break
            lam /= 2
        else:
            break
        th, ll, g, H = tn, lln, gn, Hn
    return th, ll


def theta_block(S, U, V, th, t, free):
    if not free:
        return th, t
    n = len(S["u"]); Ad = torch.empty(n, 10, dtype=torch.float64)
    for a in range(0, n, CH):
        b = min(a + CH, n); Ad[a:b] = (U[S["u"][a:b]][:, None, :] * V[S["it"][a:b]]).sum(-1).double()
    ll0, _, _ = theta_stats(S, Ad, th, t, need_h=False)
    best = None
    tcand = sorted(set([t] + ([float(q) for q in S["xq"]] if 2 in free else [])))
    for tc in tcand:
        thc, llc = newton(S, Ad, th, tc, free, NEWT)
        if best is None or llc > best[2]:
            best = (thc, tc, llc)
    th, t, ll = best
    log(f"  scalars: slate LL {ll0:.1f} -> {ll:.1f} | " + " ".join(f"{n_} {v:.4f}" for n_, v in zip(TH, th)) + f" t {t:.4f}")
    return th, t


# ---------------------------------------------------------------- gradient check (SMOKE)
def gradcheck(S):
    torch.manual_seed(0)
    m = min(300, len(S["u"]))
    sub = dict(u=S["u"][:m], it=S["it"][:m], y=S["y"][:m], x=S["x"][:m].double(), r=S["r"][:m].double())
    keep = torch.isin(S["wu"], sub["u"]); sub["wu"] = S["wu"][keep][:200]; sub["wi"] = S["wi"][keep][:200]
    if len(sub["wu"]) == 0:                       # make sure the warm-up path is exercised
        sub["wu"] = sub["u"][:20]; sub["wi"] = sub["it"][:20, 0]
    dt = torch.float64
    U = proj(torch.randn(NU, K8, dtype=dt) * 0.4); V = proj(torch.randn(NI, K8, dtype=dt) * 0.4)
    th = np.array([5.0, 0.7, 1.3, 0.9, 2.0]); t = 0.2

    def ll_auto(U_, V_, th_):
        z_ = th_[0] * (U_[sub["u"]][:, None, :] * V_[sub["it"]]).sum(-1) + th_[1] * sub["x"] + \
            th_[2] * torch.relu(sub["x"] - t) + th_[3] * sub["r"] - th_[4]
        zz = torch.cat([z_, torch.zeros(len(z_), 1, dtype=dt)], 1)
        return torch.log_softmax(zz, 1).gather(1, sub["y"][:, None]).sum() + th_[0] * (U_[sub["wu"]] * V_[sub["wi"]]).sum()

    Ua = U.clone().requires_grad_(True); Va = V.clone().requires_grad_(True)
    tha = torch.tensor(th, dtype=dt, requires_grad=True)
    L = ll_auto(Ua, Va, tha); L.backward()
    llU, gU = slate_grad(sub, U, V, th, t, "U", dt=dt); _, gV = slate_grad(sub, U, V, th, t, "V", dt=dt)
    Ad = (U[sub["u"]][:, None, :] * V[sub["it"]]).sum(-1)
    lls, gth, Hth = theta_stats(sub, Ad, th, t)
    Ha = torch.autograd.functional.hessian(lambda q: ll_auto(U, V, q), torch.tensor(th, dtype=dt))
    warm = float(th[0] * (U[sub["wu"]] * V[sub["wi"]]).sum())
    rel = lambda a, b: float((a - b).abs().max() / (b.abs().max() + 1e-12))
    errs = dict(ll=abs(llU - float(L)) / abs(float(L)), U=rel(gU, Ua.grad), V=rel(gV, Va.grad),
                ll_th=abs(lls + warm - float(L)) / abs(float(L)),
                g_th=rel(gth[[1, 2, 3, 4]], tha.grad[[1, 2, 3, 4]]),          # beta's autograd includes the warm-up term
                g_beta=abs(float(gth[0]) + float((U[sub["wu"]] * V[sub["wi"]]).sum()) - float(tha.grad[0])) / abs(float(tha.grad[0])),
                H_th=rel(Hth, Ha))
    # central finite differences on a few coordinates of U and V (the manual gradients)
    fd = []
    for which in ("U", "V"):
        idx = (sub["u"][:3] if which == "U" else sub["it"][:3, 0])
        for r_ in idx.tolist():
            for col in (0, 5):
                h = 1e-5; Xp =(U if which == "U" else V).clone(); Xm = Xp.clone()
                Xp[r_, col] += h; Xm[r_, col] -= h
                lp, _ = slate_grad(sub, Xp if which == "U" else U, V if which == "U" else Xp, th, t, which, dt=dt)
                lm, _ = slate_grad(sub, Xm if which == "U" else U, V if which == "U" else Xm, th, t, which, dt=dt)
                an = (gU if which == "U" else gV)[r_, col]
                fd.append(abs((lp - lm) / (2 * h) - float(an)) / max(abs(float(an)), 1e-2))
    errs["fd"] = max(fd)
    ok = all(v < 1e-6 for k, v in errs.items() if k != "fd") and errs["fd"] < 1e-4
    log("GRADCHECK " + ("OK" if ok else "FAIL") + " " + " ".join(f"{k} {v:.2e}" for k, v in errs.items()))
    assert ok, "gradient check failed"


# ---------------------------------------------------------------- one fit
def fit(cut, arm, users=None):
    S = build(cut, users)
    if SMOKE:
        gradcheck(S)
    V = torch.as_tensor(np.load(SPHV).astype(np.float32))
    assert V.shape == (NI, K8)
    nz = V.norm(dim=1) > 0
    assert ((V.norm(dim=1)[nz] - 1).abs() < 1e-3).all(), "sphfit V rows are not unit"
    th = np.array([BETA0, 0.0, 0.0, 0.0, CC0]); t = S["t0"]; free = FREE[arm]
    U = torch.zeros(NU, K8)
    if UINIT == "clickmean":      # unit click mean (slate clicks + warm-up), 0 for users without a click
        clk = S["y"] < 10; cu = S["u"][clk]; itc = S["it"][clk]; ci = itc[torch.arange(len(itc)), S["y"][clk]]
        U.index_add_(0, torch.cat([cu, S["wu"]]), V[torch.cat([ci, S["wi"]])])
        U = U / U.norm(dim=1, keepdim=True).clamp_min(1e-9)
    for o in range(OUTER):
        log(f"outer {o + 1}/{OUTER} arm {arm}")
        U = block(S, U, V, th, t, "U")
        th, t = theta_block(S, U, V, th, t, free)
        V = block(S, U, V, th, t, "V")
        th, t = theta_block(S, U, V, th, t, free)
    log(f"fit {arm} done: " + " ".join(f"{n_} {v:.4f}" for n_, v in zip(TH, th)) + f" t {t:.4f}; users with U != 0 "
        f"{int((U.norm(dim=1) > 0).sum())}")
    return U.numpy(), V.numpy(), th, t, S


def cos_rows(U, V, uu, ii):
    a = U[uu]; b = V[ii]
    na = np.linalg.norm(a, axis=1); nb_ = np.linalg.norm(b, axis=1)
    return np.where((na > 0) & (nb_ > 0), (a * b).sum(1) / np.maximum(na * nb_, 1e-12), 0.0)


# ================================================================ MODE=fit (val, C4)
if MODE == "fit":
    users = np.random.default_rng(0).choice(np.unique(e_user[pev]), SMOKE_U, replace=False) if SMOKE else None
    if ARM != "J" and not SMOKE and not NOREPRO:
        rp = f"{WORK}/repro.json"
        assert os.path.exists(rp) and json.load(open(rp)).get("ok"), "arm J has not reproduced A2 (repro.json): stop"
    if SMOKE:   # EXCOS_MATCH: our basis + production profile formula vs r5b_expo.exposure_feats on the smoke pool events
        sys.path.insert(0, os.getcwd())
        from r5b_expo import exposure_feats, first_event_mask
        sel = np.isin(r_user[vri], users); tr = vri[sel]
        base = ev_rows[np.where(e_ts < C4)[0]].ravel()
        tu, ti = r_user[tr], r_item[tr]; fm = first_event_mask(tu, e_ts[r_ev[tr]])
        ref = exposure_feats(r_user[base], r_item[base], tu, ti, fm)["ex_cos"]
        Fi, Pb, nb = expo_basis(np.r_[r_user[base], tu[fm]], np.r_[r_item[base], ti[fm]], r_user[base], r_item[base])
        own = Fi[ti].reshape(-1, 10, 24).sum(1)
        eu = (Pb[tu] + np.repeat(own, 10, 0)) / (nb[tu] + 10)[:, None]
        mine = ex_cos_of(eu, Fi[ti]); dmax = float(np.abs(mine - ref).max())
        log(f"EXCOS_MATCH max |ours - r5b_expo| {dmax:.2e} on {len(tr)} rows -> {'OK' if dmax < 1e-3 else 'FAIL'}")
        assert dmax < 1e-3
    U, V, th, t, S = fit(C4, ARM, users)
    np.save(f"{WORK}/{ARM}{SFX}_U.npy", U); np.save(f"{WORK}/{ARM}{SFX}_V.npy", V)
    uu, ii = r_user[vri], r_item[vri]
    sc = cos_rows(U, V, uu, ii)
    # diagnostic utility (without c): ex_cos of the pool rows with the fit basis and the production profile formula
    own = S["Fi"][ii].reshape(-1, 10, 24).sum(1)
    eu = (S["Pb"][uu] + np.repeat(own, 10, 0)) / (S["nb"][uu] + 10)[:, None]
    xp = ex_cos_of(eu, S["Fi"][ii])
    hk = (h_ts < C4) & np.isin(ev_of_h, pev)
    rc = r_ev[vri].astype(np.int64) * NI + ii
    hc, hn = np.unique(ev_of_h[hk] * NI + h_item[hk], return_counts=True)
    jj = np.minimum(np.searchsorted(hc, rc), max(len(hc) - 1, 0)); hh = hc[jj] == rc if len(hc) else np.zeros(len(rc), bool)
    rp_ = np.where(hh, 1.0 if REPMODE == "flag" else np.log1p(hn[jj]), 0.0)
    util = th[0] * (U[uu] * V[ii]).sum(1) + th[1] * xp + th[2] * np.maximum(xp - t, 0) + th[3] * rp_
    if SMOKE:
        m = np.isin(uu, users); sc = np.where(m, sc, np.nan); util = np.where(m, util, np.nan)
    np.save(f"{D}/mg_b9_{ARM}_cos_va{SFX}.npy", sc); np.save(f"{D}/mg_b9_{ARM}_util_va{SFX}.npy", util)
    np.save(f"{D}/mg_b9_Rva.npy", vri)
    json.dump(dict(arm=ARM, theta=dict(zip(TH, map(float, th))), t=float(t), beta0=BETA0, c0=CC0, outer=OUTER, nstep=NSTEP,
                   lscale=LSCALE, uinit=UINIT, repmode=REPMODE, smoke=SMOKE), open(f"{WORK}/{ARM}{SFX}.json", "w"), indent=1)
    m = np.isfinite(sc); y_ = y[m]
    ref_s = np.load(f"{FM2}/S_va.npy") if os.path.exists(f"{FM2}/S_va.npy") else None
    a2 = None
    if os.path.exists(A2REF):
        assert np.array_equal(np.load(A2RVA), vri), "fm_pool_rva != pool va_rowidx"
        a2 = np.load(A2REF)
    w = within_auc(sc[m], y_)
    txt = f"arm {ARM}{SFX}: cos AUC {roc_auc_score(y_, sc[m]):.5f} within {w:.4f}; util AUC {roc_auc_score(y_, util[m]):.5f} " \
          f"within {within_auc(util[m], y_):.4f}"
    if ref_s is not None:
        txt += f" | within Spearman vs refit blend S {within_spearman(sc[m], ref_s[m]):.4f}"
    if a2 is not None:
        sp_a2 = within_spearman(sc[m], a2[m]); g_a2 = float(np.corrcoef(rankdata(sc[m]), rankdata(a2[m]))[0, 1])
        txt += f" vs fm_joint_b14 within {sp_a2:.4f} global {g_a2:.4f} (fm within {within_auc(a2[m], y_):.4f})"
    log(txt + (f" (rows {m.sum()})" if not m.all() else ""))
    if ARM != "J" and os.path.exists(f"{WORK}/J{SFX}_V.npy"):
        VJ = np.load(f"{WORK}/J{SFX}_V.npy"); UJ = np.load(f"{WORK}/J{SFX}_U.npy")
        okv = (np.linalg.norm(V, axis=1) > 0) & (np.linalg.norm(VJ, axis=1) > 0)
        oku = (np.linalg.norm(U, axis=1) > 0) & (np.linalg.norm(UJ, axis=1) > 0)
        cJ = np.load(f"{D}/mg_b9_J_cos_va{SFX}.npy")
        log(f"vs arm J: mean cos(V_{ARM}, V_J) {(unit(V[okv]) * unit(VJ[okv])).sum(1).mean():.4f}, mean cos(U) "
            f"{(unit(U[oku]) * unit(UJ[oku])).sum(1).mean():.4f}, within Spearman of the cos columns {within_spearman(sc[m], cJ[m]):.4f}")
    if abs(th[2]) < 0.05 and abs(th[3]) < 0.05 and ARM != "J":
        log("NOTE: w2 and gamma fitted at ~0: the arm is a no-op (spec: report and stop)")
    if ARM == "J" and not SMOKE:
        ok = bool(a2 is not None and abs(w - 0.7891) <= 0.001 and sp_a2 >= 0.99)
        json.dump(dict(ok=ok, within=w, spearman_within=sp_a2 if a2 is not None else None), open(f"{WORK}/repro.json", "w"))
        log(f"{'REPRO_OK' if ok else 'REPRO_MISMATCH'}: within {w:.4f} (target 0.7891 +- 0.001), within Spearman vs "
            f"fm_joint_b14_va {sp_a2 if a2 is not None else float('nan'):.4f} (>= 0.99)")
    log(f"saved {D}/mg_b9_{ARM}_cos_va{SFX}.npy, _util_va{SFX}.npy, {D}/mg_b9_Rva.npy, {WORK}/{ARM}{SFX}_{{U,V}}.npy")

# ================================================================ MODE=final (C7)
if MODE == "final":
    vd = json.load(open(f"{WORK}/verdict.json")) if os.path.exists(f"{WORK}/verdict.json") else {}
    users = np.random.default_rng(0).choice(np.unique(e_user[nEt:]), SMOKE_U, replace=False) if SMOKE else None
    U, V, th, t, S = fit(C7, ARM, users)
    np.save(f"{WORK}/{ARM}_final{SFX}_U.npy", U); np.save(f"{WORK}/{ARM}_final{SFX}_V.npy", V)
    er = np.arange(nRt, len(r_ev))                                   # eval.npz row order
    sc = cos_rows(U, V, r_user[er], r_item[er])
    if SMOKE:
        sc = np.where(np.isin(r_user[er], users), sc, np.nan)
    assert len(sc) == 529390 and (SMOKE or np.isfinite(sc).all())
    np.save(f"{D}/mg_b9_struct_ev{SFX}.npy", sc)
    log(f"eval cos: sd {np.nanstd(sc):.4f} (A2 eval 0.3605), zero rows {100 * np.mean(sc == 0):.2f}% (A2 0.56%)")
    if not SMOKE:
        va = np.load(f"{D}/mg_b9_{ARM}_cos_va.npy"); np.save(f"{D}/mg_b9_struct_va.npy", va); np.save(f"{D}/mg_b9_struct_Rva.npy", vri)
        log(f"saved {D}/mg_b9_struct_ev.npy (eval.npz row order), {D}/mg_b9_struct_va.npy + _Rva.npy (val sd {va.std():.4f})")
        if vd.get("verdict") == "PASS" and vd.get("arm") == ARM and os.path.exists(f"{FM2}/S_ev.npy"):
            import pandas as pd
            erid = P["ev_rowid"]; a2p = f"{FM2}/a2parts"
            assert np.array_equal(np.load(f"{a2p}/ev_rowid.npy").astype(str), erid.astype(str))
            Mx = pd.Series(sc).groupby(ev_rev).transform("mean").values; cev = sc - Mx; cev = cev / cev.std()
            cev = pd.Series(cev, index=ev_rowid_npz).loc[erid].values
            Sev, Rev, Jev = np.load(f"{FM2}/S_ev.npy"), np.load(f"{a2p}/a1terms_ev.npy"), np.load(f"{a2p}/j14cen_ev.npy")
            g = vd["g"]
            col = (Sev + Rev + g * cev) if vd["form"] == "b" else (Sev + Rev + 0.105 * Jev + g * cev)
            a2ev = Sev + Rev + 0.105 * Jev
            log(f"candidate form ({vd['form']}) g {g:.3f}: eval rank corr vs the a2 set {np.corrcoef(rankdata(col), rankdata(a2ev))[0, 1]:.5f}")
            os.makedirs(f"{FM2}/c", exist_ok=True); np.save(f"{FM2}/c/b9_{ARM}_{vd['form']}_ev.npy", col)
            pd.DataFrame({"rowid": erid, "predicted_probability": rankdata(col) / (len(col) + 1)}).to_csv(
                "box2_r7joint_a2b9.csv", index=False)
            log("wrote box2_r7joint_a2b9.csv (ev_rowid order; NOT uploaded)")
        else:
            log("no PASS verdict for this arm (or no $FM2/S_ev.npy): columns only, no CSV")
    log("B9_FINAL_DONE")
