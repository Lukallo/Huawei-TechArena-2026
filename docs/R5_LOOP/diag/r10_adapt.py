# Discoverer round 10, D7: does the sampler react to clicks? After a click on group g at event t-1, the share of g
# among the fresh slots of event t, minus the user's leave-event-out share of g. Control: the group of a skipped item
# of event t-1 (same event, not clicked). Twin v3 has a static pi_u, so its numbers are the null. By gap bins.
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r6_common import *
R = load_real(); cand, Yr, eu, ets, hoff, hitem = (R[k] for k in ('cand', 'Y', 'eu', 'ets', 'hoff', 'hitem')); del R
REPr, _ = rep_flags(cand, hoff, hitem); del hitem, hoff
TW = np.load('data/twin_v3/twin.npz'); lab = np.load('data/twin_v3/truth.npz')['lab']
W = {'real': (cand, Yr.astype(bool), REPr), 'twin': (TW['C'], TW['y'].astype(bool), TW['rep'])}; del TW
nE = len(eu); order = np.lexsort((ets, eu)); ue = eu[order]
P = np.full(nE, -1, np.int64); P[order[1:]] = np.where(ue[1:] == ue[:-1], order[:-1], -1)
gap = np.where(P >= 0, (ets - ets[np.maximum(P, 0)]) / 3600, np.nan)
rng = np.random.default_rng(0)
for wn, (C, Y, REP) in W.items():
    L = lab[C]; fr = ~REP & (L >= 0)
    cnt = np.zeros((nE, K), np.int16); np.add.at(cnt, (np.repeat(np.arange(nE), 10)[fr.ravel()], L[fr]), 1)
    nf = cnt.sum(1)
    ucnt = np.zeros((NU, K)); np.add.at(ucnt, eu, cnt); un = ucnt.sum(1)
    has = Y.any(1); k_clk = Y.argmax(1)
    okp = (P >= 0) & (nf > 0)
    pp = np.maximum(P, 0)
    gclk = L[pp, k_clk[pp]]
    # a random skipped fresh slot of the previous event
    sk_k = np.array([rng.choice(np.flatnonzero(~Y[e] & fr[e])) if (~Y[e] & fr[e]).any() else -1 for e in pp]) if False else None
    # vectorised: pick the first skipped fresh slot after a random rotation
    rot = rng.integers(0, 10, nE); idx = (rot[:, None] + np.arange(10)[None]) % 10
    cand_sk = (~Y & fr)[np.arange(nE)[:, None], idx]; first = cand_sk.argmax(1); sk_k = idx[np.arange(nE), first]; sk_ok = cand_sk.any(1)
    gsk = L[pp, sk_k[pp]]
    def excess(g, m):
        e = np.flatnonzero(m); gg = g[e]
        share_t = cnt[e, gg] / nf[e]
        loo = (ucnt[eu[e], gg] - cnt[e, gg]) / np.maximum(un[eu[e]] - nf[e], 1)
        ok_ = (un[eu[e]] - nf[e]) >= 30
        return (share_t - loo)[ok_]
    line = []
    for a, b in ((0, 0.25), (0.25, 2), (2, 12), (12, 48), (48, 1e9)):
        mg_ = okp & (gap >= a) & (gap < b)
        xc = excess(gclk, mg_ & has[pp] & (gclk >= 0) & fr[pp, k_clk[pp]])
        xs = excess(gsk, mg_ & sk_ok[pp] & (gsk >= 0))
        line.append(f'gap[{a:g},{b:g})h clicked-group {xc.mean():+.4f}±{xc.std() / np.sqrt(len(xc)):.4f} (n {len(xc):,}) '
                    f'skipped-group {xs.mean():+.4f}±{xs.std() / np.sqrt(len(xs)):.4f}')
    print(f'D7 {wn}: next-slate share excess of the previous event\'s group\n   ' + '\n   '.join(line), flush=True)
log('done')
