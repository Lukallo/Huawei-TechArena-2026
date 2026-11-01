#!/usr/bin/env python3
"""loop-wasabi W1 (Q35 gate, steps 1-2): exposure-aware sphere fit on REAL data at the day-4 cutoff, in the
r7_real_ref.py frame (docs/R5_LOOP/diag/r7_common.py + r7_fit.py with WORLD=real).

  WORLD=real ARM=<arm> [HALF=0|1] python wasabi_w1_fit.py

ARM:
  base        production sphere fit (no exposure term), start = ft warm 0.5 projected to the 8-sphere
  expo_fix    + a*lpi_u(g) + b*e_u.(f_i - m_g) in every candidate utility, (a, b) frozen at (0.63, 1.78)
  expo_learn  same term, (a, b) learned (r7_lab2 ARM=expo_est exactly)
  expo_ev     per-event offset (Q32 e_u^(h), h = 10 slates): for each pre-C4 training event, the exposure profile and
              the group mix are recency-weighted over the user's EARLIER pre-C4 slates plus the event's own slate;
              (a, b) frozen at (0.63, 1.78). Warm pseudo-slates keep the static columns (no slate history before T0).
  expo_ev_learn  per-event offset, (a, b) learned.
HALF: fit only on one user half (rng(0) permutation as splithalf.py), INCLUDING its own SVD init + ft warm start, so
      the two halves share no data (non-circular split-half).
Exposure coordinates (static): r7_prep (= r5b_expo definition): impression basis on label-free pre-C4 slates + each
val user's own first val slate. Leak: pre-C4 labels only; impressions pre-C4 + own slate.
Full-data runs are scored with the r7 evaluator (light estimator, Rocchio taste-only within) plus a mean-history
taste-only within on the VAL_DAY=4 first events; per-event taste scores are saved for paired bootstrap.
"""
import os, sys
os.environ.setdefault('WORLD', 'real')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'R5_LOOP', 'diag'))
from r7_fit import *          # noqa: F401,F403  (loads the real world, PREP, EVF)

ARM = os.environ['ARM']; HALF = int(os.environ.get('HALF', -1)); HL_EV = float(os.environ.get('H_EV', 10))
AB = (0.63, 1.78)
ram(f'start {ARM} half {HALF}')
OUT = f'{TW_DIR}/w1_V_{ARM}_h{HALF}.npy'

rng0 = np.random.default_rng(0); perm = rng0.permutation(NU)
half_of_user = np.ones(NU, np.int8); half_of_user[perm[:NU // 2]] = 0
inh = (half_of_user == HALF) if HALF >= 0 else np.ones(NU, bool)


def start_vectors():
    if HALF < 0:
        return project8(run_ft(warm_w=0.5))
    p = f'{TW_DIR}/w1_ft_half{HALF}.npy'
    if os.path.exists(p):
        return np.load(p)
    m = inh[CU]
    Vn = svd_init(CU[m], CI[m])
    tr = PRE_EV[HAS[PRE_EV] & inh[eu[PRE_EV]]]
    Cw, Hw, uw = warm_events(CU[m], CI[m], CT[m], IMP, seed=0)
    cand = np.concatenate([C[tr], Cw]); Hev = np.concatenate([H[tr], Hw])
    cpos = np.r_[CPOS[tr], np.zeros(len(Cw), CPOS.dtype)]
    wt = np.r_[np.ones(len(tr), F32), np.full(len(Cw), 0.5, F32)]
    V, _ = finetune(Vn, cand.astype(np.int64), cpos, Hev, epochs=8, log=lambda *a: None, wt=wt, seed=0)
    V8 = project8(V); np.save(p, V8); log(f'half {HALF}: ft start vectors done ({len(tr):,} clicked events)')
    return V8


def per_event_cols(h=HL_EV):
    """(nE, 10, 2) [lpi, win] with a recency-weighted profile over the user's earlier pre-C4 slates + own slate."""
    G, lab, m = EVD['G4'], EVD['lab4'], EVD['m4']; lb = np.maximum(lab, 0); D = G.shape[1]
    pe = PRE_EV[np.lexsort((ets[PRE_EV], eu[PRE_EV]))]
    u_s = eu[pe]; st = np.r_[0, np.flatnonzero(u_s[1:] != u_s[:-1]) + 1]
    pos = np.arange(len(pe)) - np.repeat(st, np.diff(np.r_[st, len(pe)]))
    Cm = C[pe]; okg = lab[Cm] >= 0
    xf = G[Cm].sum(1).astype(np.float64)                                       # (n, D) slate sum of f
    xg = np.zeros((len(pe), K)); np.add.at(xg, (np.repeat(np.arange(len(pe)), 10)[okg.ravel()], lab[Cm][okg]), 1.0)
    xn = okg.sum(1).astype(np.float64)
    d = np.exp(-1.0 / h)
    Sf = np.zeros((len(pe), D)); Sg = np.zeros((len(pe), K)); Sn = np.zeros(len(pe))
    # S_j = d * S_{j-1} + x_{j-1}  (weight 1 on the newest earlier slate, exp(-k/h) on the k-th newest)
    for j in range(1, pos.max() + 1):
        r = np.flatnonzero(pos == j)
        Sf[r] = d * Sf[r - 1] + xf[r - 1]; Sg[r] = d * Sg[r - 1] + xg[r - 1]; Sn[r] = d * Sn[r - 1] + xn[r - 1]
    nug_all = np.bincount(lb[C[PRE_EV]].ravel()[(lab[C[PRE_EV]] >= 0).ravel()], minlength=K).astype(float)
    pg = nug_all / nug_all.sum()
    e = unit(Sf + xf)                                                          # profile incl. own slate
    pi = (Sg + xg + 5 * pg) / (Sn + xn + 5)[:, None]
    g = lb[Cm]
    lpi = np.log(pi[np.arange(len(pe))[:, None], g] / pg[g])
    win = np.einsum('bd,bkd->bk', e, G[Cm]) - np.einsum('bd,bkd->bk', e, m[g])
    X = np.zeros((len(eu), 10, 2), np.float32); X[pe] = np.stack([lpi, win], 2)
    log(f'per-event offsets (h={h:g}): lpi sd {lpi.std():.3f}, win sd {win.std():.3f} | static lpi sd '
        f'{SF0[PRE_EV][..., 0].std():.3f}, win sd {SF0[PRE_EV][..., 1].std():.3f}; corr(win) '
        f'{np.corrcoef(win.ravel(), SF0[pe][..., 1].ravel())[0, 1]:.3f}')
    return X


class HalfFit(SphFit):
    def __init__(self, V0, ev_cols=None, fix_ab=None, **o):
        super().__init__(V0, **o)
        if HALF >= 0:
            self.tr_ev = self.tr_ev[inh[eu[self.tr_ev]]]; self.dv_ev = self.dv_ev[inh[eu[self.dv_ev]]]
            wk = inh[self.w_u]; self.w_u, self.w_i, self.w_c = self.w_u[wk], self.w_i[wk], self.w_c[wk]
            if o.get('expo'):
                self.X_w = self.X_w[wk]
        if ev_cols is not None:
            self.X_ev = ev_cols
        if fix_ab is not None:
            with torch.no_grad():
                self.ab.copy_(torch.tensor(fix_ab, dtype=torch.float32))
            self.ab.requires_grad_(False)


V0 = start_vectors()
SF0 = None
opts = dict(seed=0)
if ARM == 'base':
    sf = HalfFit(V0, **opts)
elif ARM in ('expo_fix', 'expo_learn'):
    sf = HalfFit(V0, expo='est', fix_ab=AB if ARM == 'expo_fix' else None, **opts)
elif ARM in ('expo_ev', 'expo_ev_learn'):
    tmp = HalfFit(V0, expo='est'); SF0 = tmp.X_ev; del tmp
    Xev = per_event_cols()
    sf = HalfFit(V0, expo='est', ev_cols=Xev, fix_ab=AB if ARM == 'expo_ev' else None, **opts)
else:
    raise SystemExit(f'unknown ARM {ARM}')
log(f'{ARM} half {HALF}: {len(sf.tr_ev):,} train events, {len(sf.dv_ev):,} dev, {len(sf.w_u):,} warm')
V = sf.fit(); np.save(OUT, V)
log(f'saved {OUT}; dev {sf.best_dev:.5f} beta {float(sf.beta):.3f} ab {sf.ab.detach().numpy().round(3).tolist()}')

if HALF < 0:
    E = EVD; vev = E['vev']; Cv = E['Cv']; Yv = Y[vev]
    # taste-only per-event within (Rocchio query = r7 evaluator; mean-history query = last-20 visible clicks)
    tR = taste_cols(V)
    Hv = H[vev]; hm = (Hv >= 0)
    qh = unit((V[Hv.clip(0)] * hm[..., None]).sum(1) / np.maximum(hm.sum(1), 1)[:, None])
    tH = np.einsum('bd,bkd->bk', qh, V[Cv])
    np.savez(f'{TW_DIR}/w1_taste_{ARM}.npz', tR=tR.astype(F32), tH=tH.astype(F32))
    has = Yv.any(1)
    def pe_within(t):
        s = t[has] + 1e-9 * np.random.default_rng(0).random(t[has].shape); sc = s[Yv[has]][:, None]
        return ((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9
    log(f'TASTE {ARM}: Rocchio within {pe_within(tR).mean():.5f} | mean-history within {pe_within(tH).mean():.5f} '
        f'(events with a click {has.sum():,}; mean-history defined for {(hm.sum(1)[has] > 0).sum():,})')
    evaluate(V, f'W1 real: {ARM}', extra=dict(dev=sf.best_dev, ab=sf.ab.detach().numpy().tolist(), beta=float(sf.beta)))
ram('end')
