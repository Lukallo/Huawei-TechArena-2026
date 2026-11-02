"""loop-magpie L2 (box build): exact-likelihood refinement of L1's signed-ALS factors + own LightGBM head.

Per cutoff c (each head-training day and the scoring cutoff):
  1. L1 fit at c: signed observed-only ridge ALS (copied from mg_l1_sals.py fit(); clicks +1, skips -A weight WS, SVD init).
  2. MNL refinement (torch CPU, Adam), warm-started at L1's (P, Q):
       - every slate with e_ts < c: 11-way softmax over the 10 shown items (utility p_u.q_i + b_i + g*rep) and a per-user
         no-click utility c_u (target = the clicked slot, or slot 10 for a no-click slate);
       - every (user, item) history-log click with h_ts < c: sampled softmax against NNEG uniform random items;
       - L2 tied to the warm start: GAM * (|P-P0|^2 + |Q-Q0|^2 + |b|^2 + |c-c0|^2).
     Objective (sum form) = sum_slates CE + HW * sum_hist CE + GAM * tie; each batch optimises an unbiased 1/nS share.
     rep = 1 if the shown item is in the event's own click history (h_ts < c): the generator's repeat bonus, one global g.
  3. Laplace diagonal posterior variance of every user/item parameter (exact diagonal Hessian of the objective at the end
     point, prior 2*GAM) -> utility variance, UCB and a MacKay expected-probability column.
  4. Columns (COLS=l2: refined-factor columns + history/count/time context computed with the refined item vectors;
     COLS=both: L1's full column set from the same fit + the refined-factor columns) -> LightGBM head.

  MODE=head : train frames TRDAYS (default 1,2,3: cutoff c_d, targets in [c_d, c_d + 1 day)), scoring cutoff = VAL_DAY=4.
              Writes data/<OUTN>_va.npy (head) and data/<OUTN>_raw_va.npy (raw l2_lp11 = log 11-way click prob),
              both in pool va_rowidx order, and data/mg_l2_Rva.npy (= va_rowidx).
  MODE=final: eval events appended to the train arrays (as mg_l1_sals.py MODE=final); frames TRDAYS (default 1..6),
              scoring cutoff 27 Jan. Writes data/l1/<OUTN>_ev.npy, data/l1/<OUTN>_raw_ev.npy (eval.npz row order),
              data/l1/mg_l2_Rev.npy (= arange).
  SMOKE=1   : same code path on SMOKE_U (2000) random scored users (train frames and scored events restricted to them;
              fits still use all data), SW=2, EP=1, NR=20, one train day; outputs get the suffix _smoke and hold NaN on
              rows outside the subset. Runs in minutes.
  env: DATA_DIR, POOL, MODE, K, A, LAM, WS, SW, INIT, EP, LR, GAM, HW, BS, NNEG, REP, HDEDUP, COLS, TRDAYS, NR, NSEED, NT,
       OUTN, SMOKE, SMOKE_U
Leak: the fit and the refinement at cutoff c read only slates (impressions + labels) with e_ts < c and history entries with
h_ts < c. A scored row contributes only its own slate (the 10 shown items, for the within-slate columns) and its own
history entries with h_ts < c. Head training rows at cutoff c' use the c' fit/refinement. No other user's later slates and
no eval labels are read (eval rows carry dummy labels that are never inside any fit: all eval e_ts >= 27 Jan, asserted).
"""
import os, time
import numpy as np
import scipy.sparse as sp
from scipy.special import logsumexp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as TF

E = os.environ.get
D = E("DATA_DIR", "data"); C4 = 1737676800; C7 = C4 + 3 * 86400; DAY = 86400
MODE = E("MODE", "head"); assert MODE in ("head", "final", "lib"), MODE   # lib: mg_head.py adapter import, runs nothing
SMOKE = int(E("SMOKE", 0)); SMOKE_U = int(E("SMOKE_U", 2000))
K = int(E("K", 16)); A = float(E("A", 0.3)); LAM = float(E("LAM", 3.0)); WS = float(E("WS", 0.1))
SW = int(E("SW", 2 if SMOKE else 20)); INIT = E("INIT", "svd")
EP = int(E("EP", 1 if SMOKE else 7)); LR = float(E("LR", 0.003)); GAM = float(E("GAM", 0.1)); HW = float(E("HW", 0.5))
BS = int(E("BS", 4096)); NNEG = int(E("NNEG", 9)); REP = int(E("REP", 1)); HDEDUP = int(E("HDEDUP", 0))
COLS = E("COLS", "l2"); assert COLS in ("l2", "both"), COLS
NT = int(E("NT", 6)); NSEED = int(E("NSEED", 1))
NR = int(E("NR", 20 if SMOKE else (600 if MODE == "head" else 660)))
_trd = ("3" if MODE == "head" else "6") if SMOKE else ("1,2,3" if MODE == "head" else "1,2,3,4,5,6")
TRDAYS = [int(x) for x in E("TRDAYS", _trd).split(",")]
OUTN = E("OUTN", "mg_l2") + ("_smoke" if SMOKE else "")
CH = 20000   # events per feature chunk
torch.set_num_threads(NT)
t0 = time.time()


def log(*a):
    print(*a, f"[{time.time()-t0:.0f}s]", flush=True)


log(f"MODE {MODE} SMOKE {SMOKE} K {K} A {A} LAM {LAM} WS {WS} SW {SW} INIT {INIT} | EP {EP} LR {LR} GAM {GAM} HW {HW} "
    f"BS {BS} NNEG {NNEG} REP {REP} HDEDUP {HDEDUP} | COLS {COLS} TRDAYS {TRDAYS} NR {NR} NSEED {NSEED} OUTN {OUTN}")

# ---------------------------------------------------------------- data
z = np.load(f"{D}/train.npz")
r_ev, r_user, r_item, r_click = z["r_ev"], z["r_user"], z["r_item"], z["r_click"]
e_user, e_ts, e_tb, e_dt, h_off, h_item, h_ts = z["e_user"], z["e_ts"], z["e_tb"], z["e_dt"], z["h_off"], z["h_item"], z["h_ts"]
NU, NI = 54456, 50000
nEt, nRt = len(e_user), len(r_ev)
if MODE == "final":
    # as mg_l1_sals.py MODE=final: eval events appended (shared vocab), dummy labels 0, never inside any fit (e_ts >= C7)
    ev = np.load(f"{D}/eval.npz", allow_pickle=False)
    nHt = len(h_item)
    assert ev["e_ts"].min() >= C7 and e_ts.max() < C7
    r_ev = np.concatenate([r_ev, ev["r_ev"].astype(np.int64) + nEt]); r_user = np.concatenate([r_user, ev["r_user"]])
    r_item = np.concatenate([r_item, ev["r_item"]]); r_click = np.concatenate([r_click, np.zeros(len(ev["r_ev"]), r_click.dtype)])
    e_user = np.concatenate([e_user, ev["e_user"]]); e_ts = np.concatenate([e_ts, ev["e_ts"]])
    e_tb = np.concatenate([e_tb, ev["e_tb"]]); e_dt = np.concatenate([e_dt, ev["e_dt"]])
    h_off = np.concatenate([h_off[:-1], ev["h_off"] + nHt]); h_item = np.concatenate([h_item, ev["h_item"]])
    h_ts = np.concatenate([h_ts, ev["h_ts"]])
nE_all = len(e_user)
ev_of_h = np.repeat(np.arange(nE_all), np.diff(h_off)).astype(np.int64); hu = e_user[ev_of_h]
ord_ev = np.argsort(r_ev, kind="stable"); ev_rows = ord_ev.reshape(-1, 10)   # ev_rows[e] = the 10 rows of event e
assert len(h_off) == nE_all + 1 and len(ev_of_h) == len(h_item) == len(h_ts)
assert ev_rows.shape == (nE_all, 10) and (r_ev[ev_rows] == np.arange(nE_all)[:, None]).all()
assert (e_user[r_ev] == r_user).all()
assert r_user.max() < NU and r_item.max() < NI and h_item.max() < NI and e_user.max() < NU
if MODE == "final":
    assert (ev_rows[nEt:] >= nRt).all() and len(r_ev) - nRt == 529390
rk = lambda v: rankdata(v) / len(v)

# ---------------------------------------------------------------- pool (head mode only)
if MODE == "head":
    PZ = np.load(E("POOL", "C:/Users/luka/magpie_pool/pool_r6_rg.npz"))
    y = PZ["y_va"].astype(np.int8); ri = PZ["va_rowidx"].astype(np.int64)
    W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
          'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
    blend = rk(sum(W0[n] * rk(PZ[f"va_{n}"]) for n in W0)); rg = PZ["va_rglgb"]
    assert len(ri) == 479090 and len(y) == len(ri)
    pev = r_ev[ri[::10]]                                      # pool rows are grouped by event, 10 each
    assert (r_ev[ri].reshape(-1, 10) == pev[:, None]).all() and len(np.unique(pev)) == len(pev)
    assert (r_click[ri] == y).all() and e_ts[pev].min() >= C4


def within_spearman(a, b):
    Ar = rankdata(a.reshape(-1, 10), axis=1); Br = rankdata(b.reshape(-1, 10), axis=1)
    Ar -= Ar.mean(1, keepdims=True); Br -= Br.mean(1, keepdims=True)
    den = np.sqrt((Ar * Ar).sum(1) * (Br * Br).sum(1)); ok = den > 0
    return float(((Ar * Br).sum(1)[ok] / den[ok]).mean())


def within_auc(s, yy):
    S = s.reshape(-1, 10); Y = yy.reshape(-1, 10); has = Y.sum(1) == 1
    S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
    return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)


def report(name, s, ref=None):
    """pool-order scores; NaN rows (SMOKE subset) are dropped event-wise."""
    m = np.isfinite(s) & (np.isfinite(ref) if ref is not None else True); mm = m.reshape(-1, 10)
    assert (mm.all(1) == mm.any(1)).all(), "partial events in report"
    ss, yy = s[m], y[m]
    txt = (f"{name:28s} AUC {roc_auc_score(yy, ss):.5f} within-AUC {within_auc(ss, yy):.4f} | within Spearman vs blend "
           f"{within_spearman(ss, blend[m]):.4f} vs rglgb {within_spearman(ss, rg[m]):.4f}")
    if ref is not None:
        txt += f" vs L1raw {within_spearman(ss, ref[m]):.4f}"
    log(txt + (f" (rows {m.sum()})" if not m.all() else ""))


def to_pool(Xrows, vals):
    pos = np.full(len(r_ev), -1, np.int64); pos[Xrows] = np.arange(len(Xrows))
    j = pos[ri]; out = np.full(len(ri), np.nan); ok = j >= 0
    out[ok] = vals[j[ok]]
    if not SMOKE:
        assert ok.all()
    return out


# ---------------------------------------------------------------- L1 fit (copied from mg_l1_sals.py fit(), BIAS=0)
def fit(cut, seed=0):
    """signed ALS at cutoff `cut`: impressions/labels with e_ts < cut, history entries with h_ts < cut."""
    pre_row = (e_ts < cut)[r_ev]
    cu, ci, cc = r_user[pre_row], r_item[pre_row], r_click[pre_row]
    hk = h_ts < cut
    pos = np.unique(np.concatenate([hu[hk].astype(np.int64) * NI + h_item[hk], cu[cc == 1].astype(np.int64) * NI + ci[cc == 1]]))
    skp = np.unique(cu[cc == 0].astype(np.int64) * NI + ci[cc == 0]); skp = skp[~np.isin(skp, pos)]
    U = np.concatenate([pos // NI, skp // NI]).astype(np.int32); I = np.concatenate([pos % NI, skp % NI]).astype(np.int32)
    T = np.concatenate([np.ones(len(pos)), -A * np.ones(len(skp))])
    Wt = np.concatenate([np.ones(len(pos)), WS * np.ones(len(skp))])
    Wu = sp.csr_matrix((Wt, (U, I)), shape=(NU, NI)); WTu = sp.csr_matrix((Wt * T, (U, I)), shape=(NU, NI))
    Wi = Wu.T.tocsr(); WTi = WTu.T.tocsr()
    rng = np.random.default_rng(seed)

    def solve(Wm, WTm, F, n):
        Z = (F[:, :, None] * F[:, None, :]).reshape(len(F), -1)
        G = np.asarray(Wm @ Z).reshape(n, F.shape[1], F.shape[1]); b = np.asarray(WTm @ F)
        G[:, np.arange(F.shape[1]), np.arange(F.shape[1])] += LAM
        return np.linalg.solve(G, b[:, :, None])[:, :, 0], G, b

    Q = rng.normal(0, 0.1, (NI, K))
    if INIT == "svd":
        from scipy.sparse.linalg import svds
        _, sv, vt = svds(WTu.astype(np.float64), k=K, random_state=seed)
        Q = vt.T * np.sqrt(sv)[None, :] + rng.normal(0, 1e-3, (NI, K))
    for s in range(SW):
        P, G, b = solve(Wu, WTu, Q, NU)
        Q, _, _ = solve(Wi, WTi, P, NI)
    P, G, b = solve(Wu, WTu, Q, NU)
    cnt = dict(u_clk=np.bincount(pos // NI, minlength=NU), u_skip=np.bincount(skp // NI, minlength=NU),
               i_clk=np.bincount(pos % NI, minlength=NI), i_skip=np.bincount(skp % NI, minlength=NI),
               i_rclk=np.bincount(ci[cc == 1], minlength=NI), i_rimp=np.bincount(ci, minlength=NI),
               i_hist=np.bincount(h_item[hk], minlength=NI))
    log(f"L1 fit cut {cut}: obs {len(U)} (pos {len(pos)}, skip {len(skp)}) K {K} A {A} LAM {LAM} WS {WS} SW {SW} {INIT}")
    assert np.isfinite(P).all() and np.isfinite(Q).all()
    return dict(P=P.astype(np.float32), Q=Q.astype(np.float32), G=G.astype(np.float32), cnt=cnt, cut=cut)


# ---------------------------------------------------------------- shared column helpers
def rep_codes(cut):
    """(event, item) codes of history entries with h_ts < cut (each event's own click history before the cutoff)."""
    hk = h_ts < cut
    return np.unique(ev_of_h[hk] * NI + h_item[hk])


def rep_of_rows(rows, codes):
    return np.isin(r_ev[rows].astype(np.int64) * NI + r_item[rows], codes).astype(np.float32)


def add_rel(c, nE, names, sm=()):
    for nm in names:
        M = c[nm].reshape(nE, 10).astype(np.float64)
        c[nm + "_dmax"] = (M - M.max(1, keepdims=True)).ravel()
        c[nm + "_dmean"] = (M - M.mean(1, keepdims=True)).ravel()
        c[nm + "_rk"] = (rankdata(M, axis=1) / 10).ravel()
        if nm in sm:
            lse = logsumexp(M, axis=1, keepdims=True)
            c[nm + "_sm"] = (M - lse).ravel(); c[nm + "_lse"] = np.repeat(lse.ravel(), 10)


def ctx_cols(E_, it, er, qn, cnt, cut):
    """own-history (h_ts < cut, as L1's HCUT=1), count and time columns for the events E_ (rows in ev_rows order)."""
    nE = len(E_); u = e_user[E_]; c = {}
    lo, hi = h_off[E_], h_off[E_ + 1]; ln = hi - lo
    hidx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if ln.sum() else np.zeros(0, np.int64)
    he = np.repeat(np.arange(nE), ln); hit = h_item[hidx]; hts = h_ts[hidx]
    keep = hts < cut
    he, hit, hts = he[keep], hit[keep], hts[keep]; ln = np.bincount(he, minlength=nE)
    hs = np.zeros((nE, qn.shape[1]), np.float32); np.add.at(hs, he, qn[hit])
    hm = hs / np.maximum(ln, 1)[:, None]
    c["hmean_dot"] = (hm[er] * qn[it]).sum(1)
    hmn = hm / (np.linalg.norm(hm, axis=1, keepdims=True) + 1e-6); c["hmean_cos"] = (hmn[er] * qn[it]).sum(1)
    c["hlen"] = ln[er].astype(np.float32)
    last = np.full(nE, -1, np.int64); lts = np.zeros(nE)
    if len(hit):
        o = np.lexsort((hts, he)); ends = np.cumsum(ln) - 1; okE = ln > 0
        last[okE] = hit[o][ends[okE]]; lts[okE] = hts[o][ends[okE]]
    lq = np.where((last >= 0)[:, None], qn[np.maximum(last, 0)], 0)
    c["last_cos"] = (lq[er] * qn[it]).sum(1)
    c["dt_last"] = np.where(ln > 0, (e_ts[E_] - lts) / 3600.0, -1)[er]
    mx = np.full(len(it), -2.0, np.float32); smx = np.zeros(len(it), np.float32); same = np.zeros(len(it), np.float32)
    for j in range(10):                  # he is sorted by event, so np.repeat(rj, ln) lines up with hit
        rr = np.repeat(np.arange(nE) * 10 + j, ln)
        cs = (qn[it[rr]] * qn[hit]).sum(1)
        np.maximum.at(mx, rr, cs); np.add.at(smx, rr, cs); np.add.at(same, rr, (it[rr] == hit).astype(np.float32))
    c["hmax_cos"] = np.where(ln[er] > 0, mx, 0); c["hmean_cos2"] = smx / np.maximum(ln[er], 1); c["h_same"] = same
    # round cos-type history columns: the torch refinement is not bit-reproducible across runs, and repeat candidates sit
    # at cos ~1.0, so float noise flipped near-ties in the slate-relative ranks (box LEAKTEST false positive on hmax_cos_rk)
    for n in ("hmax_cos", "hmean_cos", "hmean_cos2", "last_cos", "hmean_dot"):
        c[n] = np.round(c[n].astype(np.float64), 4).astype(np.float32)
    c["u_clk"] = cnt["u_clk"][u][er]; c["u_skip"] = cnt["u_skip"][u][er]
    c["i_clk"] = cnt["i_clk"][it]; c["i_skip"] = cnt["i_skip"][it]; c["i_hist"] = cnt["i_hist"][it]
    c["i_rimp"] = cnt["i_rimp"][it]; c["i_ctr"] = (cnt["i_rclk"][it] + 0.5) / (cnt["i_rimp"][it] + 8)
    c["e_tb"] = e_tb[E_][er]; c["e_dt"] = e_dt[E_][er]
    return c


def stack(out, evs):
    names = list(out[0])
    X = np.column_stack([np.concatenate([o[n] for o in out]).astype(np.float32) for n in names])
    rows = ev_rows[evs].ravel()
    assert X.shape == (len(rows), len(names)) and len(set(names)) == len(names)
    bad = [n for j, n in enumerate(names) if not np.isfinite(X[:, j]).all()]
    assert not bad, f"non-finite columns {bad}"
    return X, names, rows


# ---------------------------------------------------------------- L1 columns (as mg_l1_sals.py event_features, HCUT=1, BIAS=0)
def event_features(F, evs, raw_only=False):
    """With HCUT=1 the scored rows carry no post-cutoff own history, so L1's fold-in is the identity (pf = P[u])."""
    P, Q, G, cut = F["P"], F["Q"], F["G"], F["cut"]
    qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-6)
    out = []
    for s in range(0, len(evs), CH):
        E_ = evs[s:s + CH]; nE = len(E_); u = e_user[E_]
        rows = ev_rows[E_].ravel(); it = r_item[rows]; er = np.repeat(np.arange(nE), 10)
        pf = P[u]; q = Q[it]; c = {}
        c["dotf"] = (pf[er] * q).sum(1)
        pfn = pf / (np.linalg.norm(pf, axis=1, keepdims=True) + 1e-6); c["cosf"] = (pfn[er] * qn[it]).sum(1)
        if raw_only:
            out.append(c); continue
        Gi = np.linalg.inv(G[u])
        q3 = q.reshape(nE, 10, -1); c["pvar"] = np.einsum("ejk,ekl,ejl->ej", q3, Gi, q3).ravel()
        c["pnorm"] = np.linalg.norm(pf, axis=1)[er]; c["qnorm"] = np.linalg.norm(q, axis=1)
        c["dot_ucb"] = c["dotf"] + np.sqrt(np.maximum(c["pvar"], 0))
        c.update(ctx_cols(E_, it, er, qn, F["cnt"], cut))
        add_rel(c, nE, ["dotf", "cosf", "hmean_cos", "hmax_cos", "dot_ucb", "pvar", "last_cos", "i_ctr", "qnorm"],
                sm=("dotf", "cosf", "dot_ucb"))
        out.append(c)
    return stack(out, evs)


# ---------------------------------------------------------------- L2 refinement
def refine(F, cut, seed=0, cb=None):
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    pre = np.where(e_ts < cut)[0]
    rows = ev_rows[pre]                                                   # (nS, 10)
    clk = r_click[rows].astype(np.int64)
    assert (clk.sum(1) <= 1).all(), "slate with more than one click"
    S_y = torch.tensor(np.where(clk.sum(1) > 0, clk.argmax(1), 10).astype(np.int64))
    S_it = torch.tensor(r_item[rows].astype(np.int64)); S_u = torch.tensor(e_user[pre].astype(np.int64))
    codes = rep_codes(cut)
    S_rep = torch.tensor(rep_of_rows(rows.ravel(), codes).reshape(-1, 10)) if REP else torch.zeros(len(pre), 10)
    hk = h_ts < cut
    hp = np.unique(hu[hk].astype(np.int64) * NI + h_item[hk])
    if HDEDUP:   # drop history pairs that are already pre-cutoff slate clicks (they enter through the slate term)
        sc = rows[clk == 1]
        hp = hp[~np.isin(hp, r_user[sc].astype(np.int64) * NI + r_item[sc])]
    H_u = torch.tensor(hp // NI); H_i = torch.tensor(hp % NI)
    nS, nH = len(pre), len(hp)
    assert nS > 0 and S_it.shape == (nS, 10) and S_rep.shape == (nS, 10)
    P0 = torch.tensor(F["P"]); Q0 = torch.tensor(F["Q"])
    assert P0.shape == (NU, K) and Q0.shape == (NI, K)
    with torch.no_grad():   # no-click utility init: logit(no-click rate) + mean slate log-sum-exp under the warm start
        lse = torch.cat([torch.logsumexp((P0[S_u[a:a + 65536]][:, None, :] * Q0[S_it[a:a + 65536]]).sum(-1), 1)
                         for a in range(0, nS, 65536)])
    rnc = float((S_y == 10).float().mean()); assert 0 < rnc < 1
    c0 = float(np.log(rnc / (1 - rnc)) + float(lse.mean()))
    C0 = torch.full((NU,), c0)
    P = torch.nn.Parameter(P0.clone()); Q = torch.nn.Parameter(Q0.clone())
    bi = torch.nn.Parameter(torch.zeros(NI)); cu = torch.nn.Parameter(C0.clone()); gr = torch.nn.Parameter(torch.zeros(()))
    opt = torch.optim.Adam([P, Q, bi, cu, gr], lr=LR)
    nb = (nS + BS - 1) // BS; hb = (nH + nb - 1) // nb if nH else 0; hwt = HW * nH / nS
    log(f"refine cut {cut}: slates {nS} (no-click {rnc:.3f}), history pairs {nH}, c0 {c0:.3f}, {nb} batches/epoch")

    def snapshot():
        return dict(P=P.detach().numpy().copy(), Q=Q.detach().numpy().copy(), bi=bi.detach().numpy().copy(),
                    cu=cu.detach().numpy().copy(), gr=float(gr.detach()), codes=codes, cut=cut)

    for ep in range(EP):
        ps = torch.randperm(nS, generator=g); ph = torch.randperm(nH, generator=g) if nH else None
        tot = 0.0
        for b in range(nb):
            j = ps[b * BS:(b + 1) * BS]; u = S_u[j]; it = S_it[j]
            s = (P[u][:, None, :] * Q[it]).sum(-1) + bi[it] + gr * S_rep[j]
            loss = TF.cross_entropy(torch.cat([s, cu[u][:, None]], 1), S_y[j])
            if nH and HW > 0:
                k = ph[b * hb:(b + 1) * hb]
                if len(k):
                    hu_, hi_ = H_u[k], H_i[k]
                    cand = torch.cat([hi_[:, None], torch.randint(0, NI, (len(k), NNEG), generator=g)], 1)
                    hs = (P[hu_][:, None, :] * Q[cand]).sum(-1) + bi[cand]
                    loss = loss + hwt * TF.cross_entropy(hs, torch.zeros(len(k), dtype=torch.long))
            reg = (GAM / nS) * (((P - P0) ** 2).sum() + ((Q - Q0) ** 2).sum() + (bi ** 2).sum() + ((cu - C0) ** 2).sum())
            opt.zero_grad(); (loss + reg).backward(); opt.step(); tot += float(loss.detach())
        log(f"  epoch {ep} loss {tot / nb:.4f} rep coef {float(gr.detach()):.3f} mean c_u {float(cu.detach().mean()):.3f}")
        if cb is not None:
            cb(ep, snapshot())
    R = snapshot()
    # Laplace: exact diagonal Hessian of the sum-form objective at the end point, plus the tie prior 2*GAM
    with torch.no_grad():
        Pd, Qd, bd, cd, gd = P.detach(), Q.detach(), bi.detach(), cu.detach(), gr.detach()
        Hp = torch.full((NU, K), 2 * GAM); Hq = torch.full((NI, K), 2 * GAM)
        Hb = torch.full((NI,), 2 * GAM); Hc = torch.full((NU,), 2 * GAM)
        for a in range(0, nS, 65536):
            u = S_u[a:a + 65536]; it = S_it[a:a + 65536]; pu = Pd[u]; qi = Qd[it]
            s = (pu[:, None, :] * qi).sum(-1) + bd[it] + gd * S_rep[a:a + 65536]
            pi = torch.softmax(torch.cat([s, cd[u][:, None]], 1), 1); pj = pi[:, :10]
            Hp.index_add_(0, u, (pj[:, :, None] * qi ** 2).sum(1) - (pj[:, :, None] * qi).sum(1) ** 2)
            w = (pj * (1 - pj)).reshape(-1)
            Hq.index_add_(0, it.reshape(-1), w[:, None] * pu.repeat_interleave(10, 0) ** 2)
            Hb.index_add_(0, it.reshape(-1), w)
            Hc.index_add_(0, u, pi[:, 10] * (1 - pi[:, 10]))
        if nH and HW > 0:
            for a in range(0, nH, 65536):
                hu_, hi_ = H_u[a:a + 65536], H_i[a:a + 65536]
                cand = torch.cat([hi_[:, None], torch.randint(0, NI, (len(hu_), NNEG), generator=g)], 1)
                pu = Pd[hu_]; qc = Qd[cand]
                pj = torch.softmax((pu[:, None, :] * qc).sum(-1) + bd[cand], 1)
                Hp.index_add_(0, hu_, HW * ((pj[:, :, None] * qc ** 2).sum(1) - (pj[:, :, None] * qc).sum(1) ** 2))
                w = HW * (pj * (1 - pj)).reshape(-1)
                Hq.index_add_(0, cand.reshape(-1), w[:, None] * pu.repeat_interleave(NNEG + 1, 0) ** 2)
                Hb.index_add_(0, cand.reshape(-1), w)
    R.update(vP=(1 / Hp).numpy(), vQ=(1 / Hq).numpy(), vb=(1 / Hb).numpy(), vc=(1 / Hc).numpy())
    for n in ("P", "Q", "bi", "cu", "vP", "vQ", "vb", "vc"):
        assert np.isfinite(R[n]).all(), n
    assert (R["vP"] > 0).all() and (R["vQ"] > 0).all() and (R["vb"] > 0).all()
    log(f"refine done: rep coef {R['gr']:.3f}, |P-P0| {float(np.linalg.norm(R['P'] - F['P'])):.2f}, "
        f"|Q-Q0| {float(np.linalg.norm(R['Q'] - F['Q'])):.2f}, mean var p {R['vP'].mean():.4f} q {R['vQ'].mean():.4f}")
    return R


def l2_columns(R, F, evs, ctx):
    P2, Q2, b2, c2, gr = R["P"], R["Q"], R["bi"], R["cu"], R["gr"]
    vP, vQ, vb = R["vP"], R["vQ"], R["vb"]
    qn = Q2 / (np.linalg.norm(Q2, axis=1, keepdims=True) + 1e-6)
    out = []
    for s in range(0, len(evs), CH):
        E_ = evs[s:s + CH]; nE = len(E_); u = e_user[E_]
        rows = ev_rows[E_].ravel(); it = r_item[rows]; er = np.repeat(np.arange(nE), 10)
        pu = P2[u][er]; q = Q2[it]; c = {}
        c["l2_dotq"] = (pu * q).sum(1); c["l2_bi"] = b2[it]; c["l2_rep"] = rep_of_rows(rows, R["codes"])
        util = (c["l2_dotq"] + c["l2_bi"] + gr * c["l2_rep"]).astype(np.float64); c["l2_util"] = util
        cuE = c2[u].astype(np.float64)
        M = util.reshape(nE, 10); l11 = np.logaddexp(logsumexp(M, axis=1), cuE)
        c["l2_lp11"] = (M - l11[:, None]).ravel()           # log P(click this item) under the 11-way model
        c["l2_lpnc"] = (cuE - l11)[er]; c["l2_cu"] = cuE[er]; c["l2_marg"] = util - cuE[er]
        pn = P2[u] / (np.linalg.norm(P2[u], axis=1, keepdims=True) + 1e-6); c["l2_cos"] = (pn[er] * qn[it]).sum(1)
        var = ((vP[u][er] * q ** 2).sum(1) + (pu ** 2 * vQ[it]).sum(1) + vb[it]).astype(np.float64)
        assert (var > 0).all()
        c["l2_var"] = var; c["l2_ucb"] = util + np.sqrt(var)
        Ma = (util / np.sqrt(1 + np.pi * var / 8)).reshape(nE, 10)   # MacKay probit-style expected-utility shrink
        c["l2_lp11x"] = (Ma - np.logaddexp(logsumexp(Ma, axis=1), cuE)[:, None]).ravel()
        c["l2_vu"] = vP[u].sum(1)[er]; c["l2_vc"] = R["vc"][u][er]; c["l2_vi"] = vQ[it].sum(1)
        c["l2_pnorm"] = np.linalg.norm(P2[u], axis=1)[er]; c["l2_qnorm"] = np.linalg.norm(q, axis=1)
        rel = ["l2_util", "l2_cos", "l2_var", "l2_lp11x", "l2_ucb"]
        if ctx:
            c.update(ctx_cols(E_, it, er, qn, F["cnt"], R["cut"]))
            rel += ["hmean_cos", "hmax_cos", "last_cos", "i_ctr", "l2_qnorm"]
        add_rel(c, nE, rel, sm=("l2_util",))
        out.append(c)
    return stack(out, evs)


def columns(F, R, evs):
    X, names, rows = l2_columns(R, F, evs, ctx=(COLS == "l2"))
    if COLS == "both":
        X1, n1, rows1 = event_features(F, evs)
        assert (rows1 == rows).all()
        X, names = np.hstack([X1, X]), n1 + names
    assert X.shape[1] == len(names) == len(set(names))
    return X, names, rows


def frame(cd, evs):
    F = fit(cd); R = refine(F, cd)
    X, names, rows = columns(F, R, evs)
    log(f"frame cut {cd}: {len(evs)} events, {X.shape[1]} cols")
    return X, names, rows


def lgb_params():
    return dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=NT)


def smoke_filter(evs, sub):
    return evs[np.isin(e_user[evs], sub)] if SMOKE else evs


# ---------------------------------------------------------------- MODE=head
if MODE == "head":
    import lightgbm as lgb
    SUB = np.random.default_rng(0).choice(np.unique(e_user[pev]), SMOKE_U, replace=False) if SMOKE else None
    Xs, ys = [], []
    for d in TRDAYS:
        assert 1 <= d <= 3, d
        cd = C4 - (4 - d) * DAY
        tr_ev = smoke_filter(np.where((e_ts >= cd) & (e_ts < cd + DAY))[0], SUB); assert len(tr_ev) > 0
        Xd, names, rows_tr = frame(cd, tr_ev)
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8))
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    pev_s = smoke_filter(pev, SUB)
    F4 = fit(C4)
    Xr, nr, rr = event_features(F4, pev_s, raw_only=True)
    L1RAW = to_pool(rr, Xr[:, nr.index("cosf")].astype(np.float64))
    report("L1 raw cosf (warm start)", L1RAW)
    report("L1 raw dotf (warm start)", to_pool(rr, Xr[:, nr.index("dotf")].astype(np.float64)), L1RAW)

    def epoch_report(ep, R):
        u = r_user[ri]; i = r_item[ri]
        util = ((R["P"][u] * R["Q"][i]).sum(1) + R["bi"][i] + R["gr"] * rep_of_rows(ri, R["codes"])).astype(np.float64)
        M = util.reshape(-1, 10); l11 = np.logaddexp(logsumexp(M, axis=1), R["cu"][u[::10]].astype(np.float64))
        report(f"ep{ep} raw util", util, L1RAW); report(f"ep{ep} raw lp11", (M - l11[:, None]).ravel(), L1RAW)

    R4 = refine(F4, C4, cb=epoch_report)
    Xva, nva, rows_va = columns(F4, R4, pev_s); del F4, R4
    assert nva == names, "train / val column mismatch"
    for nm in [n for n in names if n.startswith("l2_") and not n.endswith(("_dmax", "_dmean", "_rk", "_lse"))]:
        report(f"raw {nm}", to_pool(rows_va, Xva[:, names.index(nm)].astype(np.float64)), L1RAW)
    raw = to_pool(rows_va, Xva[:, names.index("l2_lp11")].astype(np.float64))
    prm = lgb_params(); preds = []; yva = r_click[rows_va]
    for sd in range(NSEED):
        prm["seed"] = sd
        bst = lgb.train(prm, lgb.Dataset(Xtr, ytr, feature_name=names), NR)
        preds.append(bst.predict(Xva)); log(f"seed {sd} val AUC (own rows) {roc_auc_score(yva, preds[-1]):.5f}")
    imp = sorted(zip(bst.feature_importance("gain"), names), reverse=True)[:20]
    log("top gain: " + ", ".join(f"{n} {g:.0f}" for g, n in imp))
    sv = to_pool(rows_va, np.mean(preds, 0))
    report(f"L2 head {OUTN}", sv, L1RAW)
    assert sv.shape == (479090,) and (SMOKE or np.isfinite(sv).all())
    np.save(f"{D}/{OUTN}_va.npy", sv); np.save(f"{D}/{OUTN}_raw_va.npy", raw); np.save(f"{D}/mg_l2_Rva.npy", ri)
    log(f"saved {D}/{OUTN}_va.npy, {D}/{OUTN}_raw_va.npy, {D}/mg_l2_Rva.npy (pool va_rowidx order)")

# ---------------------------------------------------------------- MODE=final
if MODE == "final":
    import lightgbm as lgb
    ev_all = np.arange(nEt, nE_all)
    SUB = np.random.default_rng(0).choice(np.unique(e_user[ev_all]), SMOKE_U, replace=False) if SMOKE else None
    Xs, ys = [], []
    for d in TRDAYS:
        assert 1 <= d <= 6, d
        cd = C4 + (d - 4) * DAY
        tr_ev = smoke_filter(np.where((e_ts >= cd) & (e_ts < min(cd + DAY, C7)))[0], SUB); assert len(tr_ev) > 0
        assert tr_ev.max() < nEt                       # frames never contain eval events
        Xd, names, rows_tr = frame(cd, tr_ev)
        Xs.append(Xd); ys.append(r_click[rows_tr].astype(np.int8))
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys); del Xs
    log(f"train rows {len(ytr)} ctr {ytr.mean():.4f}, {len(names)} cols")
    ev_s = smoke_filter(ev_all, SUB)
    F7 = fit(C7); R7 = refine(F7, C7)
    Xev, nev, rows_ev = columns(F7, R7, ev_s); del F7, R7
    assert nev == names and (rows_ev >= nRt).all()
    prm = lgb_params(); preds = []
    for sd in range(NSEED):
        prm["seed"] = sd
        bst = lgb.train(prm, lgb.Dataset(Xtr, ytr, feature_name=names), NR)
        preds.append(rk(bst.predict(Xev))); log(f"seed {sd} done")
    nRe = len(r_ev) - nRt
    pe = np.full(nRe, np.nan); pe[rows_ev - nRt] = np.mean(preds, 0)          # eval.npz row order
    pr = np.full(nRe, np.nan); pr[rows_ev - nRt] = Xev[:, names.index("l2_lp11")]
    assert len(pe) == 529390 and (SMOKE or (np.isfinite(pe).all() and np.isfinite(pr).all()))
    os.makedirs(f"{D}/l1", exist_ok=True)
    np.save(f"{D}/l1/{OUTN}_ev.npy", pe); np.save(f"{D}/l1/{OUTN}_raw_ev.npy", pr)
    np.save(f"{D}/l1/mg_l2_Rev.npy", np.arange(nRe))
    log(f"saved {D}/l1/{OUTN}_ev.npy + {OUTN}_raw_ev.npy (eval.npz row order) + mg_l2_Rev.npy; "
        f"scored {np.isfinite(pe).sum()} rows, mean rank {np.nanmean(pe):.4f}")
