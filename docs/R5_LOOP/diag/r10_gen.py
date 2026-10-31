# Discoverer round 10: generator properties, real vs twin v3, on the same events (twin replays real users + times).
# Twin v3 has no time, no state, no fatigue, static c_u and static group appeal, so any real-minus-twin difference
# below is generator structure twin v3 lacks. All statistics are label-on-label (no model), so no leak question.
#   D1 re-impression of a never-clicked item: rate and CTR by hours since it was last shown to the same user
#   D2 has-click state: has_t vs has_{t-1} by gap, net of the user's leave-one-out rate
#   D3 group x day CTR drift (fresh rows), beyond binomial
#   D4 repeat CTR by the user's group share of the repeated item
#   D5 has-click of VAL_DAY=4 first events by delay since the cutoff, and by gap since the user's last event
#   D6 has-click by slate composition: n repeats, n previously-shown fresh items, distinct groups
# Run from the repo root.
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *

R = load_real(); cand, Yr, eu, ets, hoff, hitem = (R[k] for k in ('cand', 'Y', 'eu', 'ets', 'hoff', 'hitem')); del R
nE = len(eu)
REPr, _ = rep_flags(cand, hoff, hitem); del hitem
TW = np.load('data/twin_v3/twin.npz'); TR = np.load('data/twin_v3/truth.npz')
lab = TR['lab']; pg = TR['pg']
W = {'real': (cand, Yr.astype(bool), REPr), 'twin': (TW['C'], TW['y'].astype(bool), TW['rep'])}
del TW
log(f'events {nE:,}; mem {mem()}')

def se_diff(a, b):
    return np.sqrt(a.var() / max(len(a), 1) + b.var() / max(len(b), 1))

# per-user event order
order = np.lexsort((ets, eu)); ue = eu[order]; te = ets[order]
newu = np.r_[True, ue[1:] != ue[:-1]]
prev_ev = np.where(newu, -1, np.r_[-1, order[:-1]])          # aligned with `order`
P = np.full(nE, -1, np.int64); P[order] = prev_ev           # previous event of the same user (index) or -1
gap_h = np.where(P >= 0, (ets - ets[np.maximum(P, 0)]) / 3600, np.nan)

for wn, (C, Y, REP) in W.items():
    log(f'===================== {wn}')
    has = Y.any(1)
    # ---------------- D1: re-impressions of never-clicked items
    fu = np.repeat(eu, 10); ft = np.repeat(ets, 10); fi = C.ravel(); fy = Y.ravel(); fr = ~REP.ravel()
    o = np.lexsort((ft, fi, fu)); k_ = fu[o] * NI + fi[o]
    same = np.r_[False, k_[1:] == k_[:-1]]
    # cumulative prior impressions and clicks of (u, i), strictly earlier rows of the same key
    grp_start = np.flatnonzero(~same); gid = np.cumsum(~same) - 1
    pos = np.arange(len(o)) - grp_start[gid]
    cy = np.cumsum(fy[o].astype(np.int64)); cy_before = cy - fy[o] - np.r_[0, cy][grp_start[gid]]
    tprev = np.r_[0, ft[o][:-1]]
    n_prior = np.empty(len(o), np.int32); n_prior[o] = pos
    c_prior = np.empty(len(o), np.int64); c_prior[o] = cy_before
    g_last = np.empty(len(o)); g_last[o] = np.where(same, (ft[o] - tprev) / 3600, np.nan)
    del o, k_, same, grp_start, gid, pos, cy, tprev
    base = fr & (n_prior == 0)
    print(f'D1 {wn}: fresh rows {fr.sum():,}; never-shown CTR {fy[base].mean():.4f} (n {base.sum():,})')
    sk = fr & (n_prior >= 1) & (c_prior == 0)
    print(f'   shown-before, never clicked: share of fresh rows {sk.sum() / fr.sum():.4f}, CTR {fy[sk].mean():.4f}')
    for kmin, kmax in ((1, 1), (2, 2), (3, 99)):
        m = sk & (n_prior >= kmin) & (n_prior <= kmax)
        print(f'   n_prior {kmin}-{kmax}: share {m.sum() / fr.sum():.4f} CTR {fy[m].mean():.4f}')
    bins = [0, 0.017, 1, 6, 24, 72, 1e9]
    line = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = sk & (n_prior == 1) & (g_last >= a) & (g_last < b)
        line.append(f'[{a:g},{b:g})h n {m.sum():,} share {m.sum() / fr.sum():.4f} CTR {fy[m].mean():.4f}')
    print('   n_prior 1 by hours since last shown: ' + ' | '.join(line))
    sc = fr & (c_prior >= 1)
    print(f'   fresh-flagged but clicked before (beyond visible 20): share {sc.sum() / fr.sum():.4f}, CTR {fy[sc].mean():.4f}')
    # ---------------- D2: has-click state
    n_u = np.bincount(eu, minlength=NU); k_u = np.bincount(eu, weights=has, minlength=NU)
    loo = (k_u[eu] - has) / np.maximum(n_u[eu] - 1, 1)
    r = has - loo
    ok = (P >= 0) & (n_u[eu] >= 5)
    hp = has[np.maximum(P, 0)]
    line = []
    for a, b in ((0, 0.017), (0.017, 0.25), (0.25, 2), (2, 12), (12, 48), (48, 1e9)):
        m = ok & (gap_h >= a) & (gap_h < b)
        d = r[m & hp].mean() - r[m & ~hp].mean()
        line.append(f'gap[{a:g},{b:g})h n {m.sum():,} has {has[m].mean():.3f} d {d:+.4f}±{se_diff(r[m & hp], r[m & ~hp]):.4f}')
    print(f'D2 {wn}: r(has_t | has_t-1=1) - r(| =0):\n   ' + '\n   '.join(line))
    # two-back
    P2 = np.where(P >= 0, P[np.maximum(P, 0)], -1); ok2 = ok & (P2 >= 0) & (gap_h < 2)
    hp2 = has[np.maximum(P2, 0)]
    d = [r[ok2 & (hp + hp2 == s)].mean() for s in (0, 1, 2)]
    print(f'   gap<2h, by #clicked of last 2 events 0/1/2: r {d[0]:+.4f} {d[1]:+.4f} {d[2]:+.4f}')
    # ---------------- D3: group x day CTR drift on fresh rows
    day = np.repeat(((ets - T0) // DAY).clip(-1, 6), 10)
    g = lab[fi]; m = fr & (g >= 0) & (day >= 0)
    n = np.bincount(g[m] * 7 + day[m], minlength=K * 7).reshape(K, 7).astype(float)
    c = np.bincount(g[m] * 7 + day[m], weights=fy[m], minlength=K * 7).reshape(K, 7)
    ctr = c / n; gm = c.sum(1, keepdims=True) / n.sum(1, keepdims=True); dm = c.sum(0, keepdims=True) / n.sum(0, keepdims=True)
    exp_ = gm * dm / (c.sum() / n.sum())
    chi = ((c - exp_ * n) ** 2 / (exp_ * n * (1 - exp_))).sum()
    print(f'D3 {wn}: group x day chi2 {chi:.1f} on {(K - 1) * 6} df; max |ctr/exp - 1| {np.abs(ctr / exp_ - 1).max():.3f}')
    # persistence of the group x day residual: corr of day d and d+1 residuals
    res = ctr / exp_ - 1
    print(f'   lag-1 corr of group residuals across days: {np.mean([np.corrcoef(res[:, d], res[:, d + 1])[0, 1] for d in range(6)]):+.3f}')
    # ---------------- D4: repeat CTR by the user's group share of the repeated item
    nug = np.bincount(fu[fr & (lab[fi] >= 0)] * K + lab[fi][fr & (lab[fi] >= 0)], minlength=NU * K).reshape(NU, K).astype(float)
    pih = (nug + 5 * pg) / (nug.sum(1, keepdims=True) + 5)
    rp = REP.ravel() & (lab[fi] >= 0)
    lpi = np.log(pih[fu[rp], lab[fi][rp]] / pg[lab[fi][rp]])
    q = np.quantile(lpi, [0.2, 0.4, 0.6, 0.8]); qq = np.searchsorted(q, lpi)
    print(f'D4 {wn}: repeat CTR by lpi quintile ' + ' '.join(f'{fy[rp][qq == j].mean():.4f}' for j in range(5)))
    fm = fr & (lab[fi] >= 0); lpf = np.log(pih[fu[fm], lab[fi][fm]] / pg[lab[fi][fm]]); qf = np.searchsorted(q, lpf)
    print(f'   fresh CTR by the same lpi bins       ' + ' '.join(f'{fy[fm][qf == j].mean():.4f}' for j in range(5)))
    del nug, pih, lpi, lpf
    # ---------------- D5: has-click of val first events by delay and by gap since last event
    vev = first_events(eu, ets, C4, T0 + 7 * DAY); dl = (ets[vev] - C4) / 3600
    line = []
    for a, b in ((0, 6), (6, 12), (12, 24), (24, 48), (48, 72)):
        m = (dl >= a) & (dl < b); line.append(f'{a}-{b}h {has[vev][m].mean():.4f} (n {m.sum()})')
    print(f'D5 {wn}: val has-click by delay ' + ' | '.join(line))
    gv = gap_h[vev]
    line = []
    for a, b in ((0, 1), (1, 6), (6, 24), (24, 72), (72, 1e9)):
        m = (gv >= a) & (gv < b); line.append(f'{a:g}-{b:g}h {has[vev][m].mean():.4f} (n {m.sum()})')
    print(f'   by gap since previous event ' + ' | '.join(line) + f' | none {has[vev][np.isnan(gv)].mean():.4f}')
    # all events: has by gap
    line = []
    for a, b in ((0, 0.017), (0.017, 0.25), (0.25, 2), (2, 12), (12, 48), (48, 1e9)):
        m = (gap_h >= a) & (gap_h < b); line.append(f'[{a:g},{b:g}) {has[m].mean():.4f}')
    print(f'   all events has by gap: ' + ' '.join(line) + f' first {has[P < 0].mean():.4f}')
    # ---------------- D6: has-click by slate composition
    nrep = REP.sum(1); nsh = (n_prior.reshape(-1, 10) > 0).sum(1) - 0
    print(f'D6 {wn}: has by n repeats 0/1/2/3+: ' + ' '.join(f'{has[np.minimum(nrep, 3) == j].mean():.4f}' for j in range(4)))
    print(f'   has by n shown-before items 0/1/2/3+: ' + ' '.join(f'{has[np.minimum(nsh, 3) == j].mean():.4f}' for j in range(4)))
    L = lab[C]; oh = np.zeros((nE, K), np.int8)
    np.add.at(oh, (np.repeat(np.arange(nE), 10), np.maximum(L, 0).ravel()), 1)
    dg = (oh > 0).sum(1)
    print(f'   has by distinct groups <=5/6/7/8+: ' + ' '.join(f'{has[s].mean():.4f}' for s in (dg <= 5, dg == 6, dg == 7, dg >= 8)))
    del oh, L, fu, ft, fi, fy, fr, n_prior, c_prior, g_last
    log(f'mem {mem()}')
