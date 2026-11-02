#!/usr/bin/env python3
"""loop-magpie B3: the box's A1 `oo` item fine-tune (box/embtest.py VARIANT=oo: 11-way softmax with a learned
outside-option logit c0; the no-click slates before c join as outside-option examples) as a drop-in replacement of the
production fine-tune file of one cutoff, so fam2.sh -> sphfit.py -> pipeline.py -> box/family.py run unchanged.

  DATA_DIR=box/work/b3oo24 K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 python mg_b3_oo_ft.py 4      # one cutoff day
  DATA_DIR=box/work/b3_smoke K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=1 B3_CHECK=1 python mg_b3_oo_ft.py 4
        port check: this file's fit with the outside option OFF vs pipeline.get_ft_log (softmax_ft.finetune_log) from
        the same init -> prints PORT_OK if they agree (proves the arm differs from production ONLY by `oo`)
  python mg_b3_oo_ft.py net ARM_GATED CTL_GATED          # paired net verdict from two box/gate.py outputs

Writes exactly the name claude-dev's build_ft.py / pipeline.get_ft would write
($DATA_DIR/ft_c{c}_k{K}_r{SVD_ROW}_c{SVD_COL}_e{FT_EPOCHS}_lw{FT_LOGW}.npz, keys V, b, plus c0), and a marker
<ft>.b3oo (JSON: cutoff, example counts, learned c0, leak asserts). An existing ft file without the marker is never
overwritten or passed off as an oo one.

Recipe = production get_ft_log exactly (same SVD init as build_ft.py: log-count click matrix before c, row^-SVD_ROW,
col^-SVD_COL, svds random_state 0, unit rows; finetune_log: query = mean of the user's other logged clicks before c,
slate-less logged clicks at weight FT_LOGW with 9 impression-rate companions, scale 3, Adam lr 0.003, reg 1e-4,
batch 20k, seed 0, FT_EPOCHS) with A1's two changes, copied from box/embtest.py fit_variant(VARIANT=oo):
  - every example's softmax gets an 11th logit c0 (one learned scalar, init 0);
  - clicked-slate users need >= 2 logged clicks (as production); no-click slates before c whose user has >= 1 logged
    click before c join with target = outside option (query = mean of all the user's logged clicks before c).
Leak: everything at cutoff c reads only click-log entries with ts < c, train events with e_ts < c (their rows' r_ts and
labels) and impressions with r_ts < c; asserted below.
"""
import json
import os
import re
import sys

import numpy as np


def net(arm_f, ctl_f, bar=0.00015):
    """Paired net of two gate.py outputs (same pool + kept base, same house halves: rng(0), 2 reps x 2 halves)."""
    num = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    out = {}
    for tag, f in (("arm", arm_f), ("ctl", ctl_f)):
        txt = open(f).read()
        m = re.search(r"house refit: cand vs base (" + num + r") folds \[([^\]]*)\]", txt)
        if not m:
            print(f"B3 NET: no house line in {f}"); return 1
        folds = np.array([float(x) for x in re.findall(num, m.group(2))])
        assert len(folds) == 4, f"{f}: {len(folds)} house folds"
        al = re.search(r"alone (" + num + r")\s+within-event Spearman vs pool (" + num + ")", txt)
        out[tag] = (folds, al.groups() if al else ("?", "?"))
        print(f"  {tag}: house {folds.mean():+.5f} folds {np.round(folds, 5)}  alone {out[tag][1][0]} rho {out[tag][1][1]}")
    d = out["arm"][0] - out["ctl"][0]; k = int((d > 0).sum())
    ok = d.mean() >= bar and k == 4
    print(f"B3 VERDICT: {'PASS' if ok else 'FAIL'} net house {d.mean():+.5f} folds {np.round(d, 5)} ({k}/4 > 0); "
          f"bar >= +{bar:.5f} with 4/4")
    return 0


if len(sys.argv) > 1 and sys.argv[1] == "net":
    sys.exit(net(sys.argv[2], sys.argv[3]))

import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import svds  # noqa: E402

day = float(sys.argv[1]) if len(sys.argv) > 1 else 4
sys.argv = sys.argv[:1]
import pipeline as P  # noqa: E402
from mf import Adam, _scatter  # noqa: E402

F32 = np.float32; NI, NU, T = P.NI, P.NU, P.T
c = int(P.T0 + day * P.DAY)
CHECK = os.environ.get("B3_CHECK") == "1"
assert P.FT_LOGW > 0, "B3 swaps the FT_LOGW (finetune_log) production fine-tune: set FT_LOGW=0.3"


def svd_init():
    """build_ft.py's init, verbatim."""
    k = np.searchsorted(P.L_ts, c)
    lk, lc, _ = P.count_keys(P.L_u[:k].astype(np.int64) * P.NI + P.L_i[:k])
    X = sp.csr_matrix((np.ones(len(lk), P.F32) + np.log(lc), ((lk // P.NI), (lk % P.NI))), shape=(P.NU, P.NI))
    rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), P.SVD_ROW)) @ X
    cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), P.SVD_COL))
    _, s_, Vt_ = svds(X.astype(np.float64), k=P.K_SVD, random_state=0)
    Ve = (Vt_.T * np.sqrt(s_)).astype(P.F32)
    return Ve / (np.linalg.norm(Ve, axis=1, keepdims=True) + 1e-9)


def examples(oo):
    """Inputs of get_ft_log at cutoff c, plus (oo) the no-click slates. Every leak line is asserted here."""
    k = int(np.searchsorted(P.L_ts, c))
    assert (k == 0 or P.L_ts[k - 1] < c) and (k == len(P.L_ts) or P.L_ts[k] >= c), "click log not split at c"
    assert k == 0 or (np.diff(P.L_ts[:k]) >= 0).all(), "click log not time-sorted"
    cu, ci = P.L_u[:k].astype(np.int64), P.L_i[:k].astype(np.int64)
    A = sp.csr_matrix((np.ones(k, F32), (cu, ci)), shape=(NU, NI)); A.sum_duplicates()
    nclk = np.asarray(A.sum(1)).ravel().astype(F32)
    o = np.argsort(T["r_ev"], kind="stable")
    items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
    ts_by_ev = T["r_ts"][o].reshape(-1, 10); ev_by_ev = T["r_ev"][o].reshape(-1, 10)
    assert (ev_by_ev == np.arange(len(ev_by_ev))[:, None]).all(), "train rows are not 10 per event in event order"
    has = y_by_ev.max(1) == 1
    tr = np.where((T["e_ts"] < c) & has)[0]; tr = tr[nclk[T["e_user"][tr]] >= 2]
    nc = np.where((T["e_ts"] < c) & ~has)[0]
    nc = nc[nclk[T["e_user"][nc]] >= 1] if oo else nc[:0]
    used = np.r_[tr, nc]
    if len(used):
        assert T["e_ts"][used].max() < c and ts_by_ev[used].max() < c, "a slate example is at or after c"
    m = (T["r_click"] == 1) & (T["r_ts"] < c)
    skey = np.unique((T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]) * 100000 + (T["r_ts"][m] // 60) % 100000)
    lkey = (cu * NI + ci) * 100000 + (P.L_ts[:k] // 60) % 100000
    lm = ~np.isin(lkey, skey) & (nclk[cu] >= 2)
    rm = T["r_ts"] < c
    imp = np.bincount(T["r_item"][rm], minlength=NI).astype(np.float64)
    st = dict(cut=c, n_log=int(k), log_ts_max=int(P.L_ts[k - 1]) if k else None, n_clicked_slates=int(len(tr)),
              n_noclick_slates=int(len(nc)), n_log_examples=int(lm.sum()),
              slate_ts_max=int(T["e_ts"][used].max()) if len(used) else None, imp_rows=int(rm.sum()))
    return dict(A=A, nclk=nclk, cand=np.r_[items_by_ev[tr], items_by_ev[nc]],
                pos=np.r_[y_by_ev[tr].argmax(1), np.full(len(nc), 10)],          # 10 = outside option
                s_user=np.r_[T["e_user"][tr], T["e_user"][nc]], l_user=cu[lm], l_item=ci[lm],
                imp_cdf=np.cumsum(imp) / imp.sum(), stats=st)


def fit(Vn, X, oo, epochs, logw, batch=20_000, lr=0.003, reg=1e-4, scale=3.0, seed=0):
    """box/embtest.py fit_variant for VARIANT=oo (oo=True) / the production loss (oo=False), returning V, b, c0."""
    rng = np.random.default_rng(seed)
    A, nclk, cand, pos, s_user = X["A"], X["nclk"], X["cand"], X["pos"], X["s_user"]
    l_user, l_item, imp_cdf = X["l_user"], X["l_item"], X["imp_cdf"]
    V = (Vn * scale).astype(F32).copy(); b = np.zeros((NI, 1), F32); c0 = np.zeros((1, 1), F32)
    opt = Adam([V, b, c0] if oo else [V, b], lr)
    ns, nl = len(cand), len(l_item); d = V.shape[1]
    P.log(f"  b3 {'oo' if oo else 'plain'} c={c}: {X['stats']['n_clicked_slates']:,} clicked slates, "
          f"{X['stats']['n_noclick_slates']:,} no-click slates, {nl:,} click-log examples (weight {logw:g})")
    for ep in range(epochs):
        kind = np.r_[np.zeros(ns, np.int8), np.ones(nl, np.int8)]; idx = np.r_[np.arange(ns), np.arange(nl)]
        perm = rng.permutation(len(idx)); kind, idx = kind[perm], idx[perm]; tot = 0.0
        for s in range(0, len(idx), batch):
            kk, ii = kind[s:s + batch], idx[s:s + batch]; si, li = ii[kk == 0], ii[kk == 1]
            C = np.concatenate([cand[si], np.zeros((len(li), 10), cand.dtype)])
            ps = np.concatenate([pos[si], np.zeros(len(li), np.int64)])
            if len(li):
                C[len(si):, 0] = l_item[li]
                C[len(si):, 1:] = np.minimum(np.searchsorted(imp_cdf, rng.random((len(li), 9))), NI - 1)
            w = np.r_[np.ones(len(si), F32), np.full(len(li), logw, F32)]
            users = np.r_[s_user[si], l_user[li]]
            clicked = ps < 10
            excl = np.where(clicked, C[np.arange(len(C)), np.minimum(ps, 9)], 0).astype(np.int64)
            B = len(users); Ar = A[users]
            n = np.maximum(nclk[users] - clicked, 1)[:, None]
            q = (np.asarray(Ar @ V, dtype=F32) - V[excl] * clicked[:, None]) / n
            Vc = V[C]
            z = np.einsum("bd,bkd->bk", q, Vc) + b[C, 0]
            if oo:
                zz = np.c_[z, np.full(B, c0[0, 0], F32)]
                zz -= zz.max(1, keepdims=True); p = np.exp(zz); p /= p.sum(1, keepdims=True)
                tot -= (w * np.log(p[np.arange(B), ps] + 1e-9)).sum()
                g = p; g[np.arange(B), ps] -= 1; g *= (w / B)[:, None]
                gc0 = np.array([[g[:, 10].sum()]], F32); g = g[:, :10]
            else:
                z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
                tot -= (w * np.log(p[np.arange(B), ps] + 1e-9)).sum()
                g = p; g[np.arange(B), ps] -= 1; g *= (w / B)[:, None]
            g = g.astype(F32)
            gq = np.einsum("bk,bkd->bd", g, Vc) / n
            gV = _scatter(C.ravel(), (g[:, :, None] * q[:, None, :]).reshape(-1, d), NI)
            gV += np.asarray(Ar.T @ gq, dtype=F32)
            gV -= _scatter(excl[clicked], gq[clicked], NI)
            gV += (reg / B) * V * (np.bincount(C.ravel(), minlength=NI)[:, None] > 0)
            gb = np.bincount(C.ravel(), weights=g.ravel(), minlength=NI).astype(F32)[:, None]
            opt.step([gV, gb, gc0] if oo else [gV, gb])
        P.log(f"    b3 {'oo' if oo else 'plain'} epoch {ep + 1}/{epochs}: loss {tot / (ns + logw * nl):.4f}  "
              f"c0 {c0[0, 0]:+.3f}")
    return V, b, float(c0[0, 0])


path = (f"{P.DATA}/ft_c{c}_k{P.K_SVD}_r{P.SVD_ROW}_c{P.SVD_COL}_e{P.FT_EPOCHS}"
        f"{f'_lw{P.FT_LOGW:g}' if P.FT_LOGW > 0 else ''}.npz")
mk = path + ".b3oo"

if CHECK:
    # port check: plain loss through this file vs the production code path, same init, same epochs, same seed
    Vn = svd_init()
    V1, b1, _ = fit(Vn, examples(oo=False), False, P.FT_EPOCHS, P.FT_LOGW)
    tmp = f"{P.DATA}/b3_portcheck_c{c}_k{P.K_SVD}.npz"
    if os.path.exists(tmp):
        os.remove(tmp)
    V2, b2 = P.get_ft_log(c, Vn, tmp)
    dv = float(np.abs(V1 - V2).max()); db = float(np.abs(b1 - b2).max()); sv = float(np.abs(V2).max())
    ok = dv <= 1e-3 * sv and db <= 1e-3 * max(float(np.abs(b2).max()), 1e-3)
    P.log(f"b3 port check c={c} K={P.K_SVD} e{P.FT_EPOCHS}: max|dV| {dv:.2e} (max|V| {sv:.2f}), max|db| {db:.2e} -> "
          f"{'PORT_OK' if ok else 'PORT_MISMATCH'}")
    sys.exit(0 if ok else 1)

if os.path.exists(path):
    if not os.path.exists(mk):
        sys.exit(f"{path} exists without the B3 marker {mk}: refusing (production ft file in the arm's DATA_DIR?)")
    P.log(f"exists: {path} (B3 oo marker present)"); sys.exit(0)
Vn = svd_init()
X = examples(oo=True)
V, b, c0 = fit(Vn, X, True, P.FT_EPOCHS, P.FT_LOGW)
assert np.isfinite(V).all() and np.isfinite(b).all() and np.isfinite(c0), "non-finite oo fit"
np.savez(path, V=V, b=b, c0=np.float32(c0))
with open(mk, "w") as fh:
    json.dump(dict(variant="oo (box/embtest.py A1)", K=P.K_SVD, ft_epochs=P.FT_EPOCHS, ft_logw=P.FT_LOGW,
                   svd_row=P.SVD_ROW, svd_col=P.SVD_COL, c0=c0, leak_asserts="passed", **X["stats"]), fh)
P.log(f"B3 oo ft for c=day{day:g}: {V.shape}, c0 {c0:+.3f} -> {path}")
