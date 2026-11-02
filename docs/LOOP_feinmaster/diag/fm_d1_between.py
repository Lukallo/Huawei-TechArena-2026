# fm-discoverer D1 (1 Nov night): where does the r6_rg blend lose AUC - between events or within? Pool-only (no
# train.npz yet). 479,090 VAL_DAY=4 rows = 47,909 events of 10 consecutive rows. < 1 GB, ~2 min.
#  (a) pair-type decomposition of the global AUC: pos vs same-event negs / vs negs in other CLICK events / vs negs in
#      NO-click events, with the share of all pairs each type holds;
#  (b) oracle stakes on the blend: has-click oracle, within-event oracle, both;
#  (c) per family: event has-click AUC of several aggregators (mean / max / logsumexp / top-gap) and within-event AUC;
#  (d) two-component blend: event component and within component re-weighted separately (2-fold by event, 3 repeats);
#  (e) a single scale gamma between the within-centered part and the event-mean part of the blend rank (cross-fit).
import numpy as np, time
from scipy.stats import rankdata, norm
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time()
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
z = np.load((_FMP + "/pool_r6_rg.npz"))
y = z['y_va'].astype(np.int8); n = len(y); E = n // 10
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
rk = lambda v: rankdata(v) / len(v)
fam = {k: rk(z[f'va_{k}']) for k in W0}
blend = rk(sum(W0[k] * fam[k] for k in W0))
Y = y.reshape(E, 10); hc = Y.sum(1); assert hc.max() <= 1
print(f'rows {n} events {E} click events {hc.sum()} ({hc.mean():.4f}); blend global AUC {AUC(y, blend):.5f} [{time.time()-t0:.0f}s]')

# (a) pair-type decomposition
pos = y == 1; evid = np.repeat(np.arange(E), 10); ev_hc = np.repeat(hc, 10)
neg_same = (~pos) & (ev_hc == 1); neg_nc = (~pos) & (ev_hc == 0)
P = pos.sum(); N_same = 9 * P; N_other_click = neg_same.sum() * (P - 1); N_nc = neg_nc.sum() * P
tot = P * (~pos).sum()
def auc_pos_vs(mask_neg, s):
    m = pos | mask_neg
    return AUC(y[m], s[m])
def within_auc(s):
    S = s.reshape(E, 10)[hc == 1]; Yc = Y[hc == 1]
    sp = S[Yc == 1]; return float(((S < sp[:, None]).sum(1) + 0.5 * ((S == sp[:, None]).sum(1) - 1)).mean() / 9)
a_same = within_auc(blend)
a_nc = auc_pos_vs(neg_nc, blend)
# pos vs negs in OTHER click events: AUC over (pos, neg_same) pairs minus the same-event pairs
a_all_click = auc_pos_vs(neg_same, blend)  # includes same-event pairs
a_other = (a_all_click * P * neg_same.sum() - a_same * N_same) / N_other_click
print('(a) pair decomposition of the blend (pair share, AUC on that pair type):')
print(f'    same-event negs        share {N_same/tot:.5f}  AUC {a_same:.5f}')
print(f'    negs in other CLICK ev share {N_other_click/tot:.5f}  AUC {a_other:.5f}')
print(f'    negs in NO-click events share {N_nc/tot:.5f}  AUC {a_nc:.5f}')
print(f'    check weighted sum {(a_same*N_same + a_other*N_other_click + a_nc*N_nc)/tot:.5f}')

# (b) oracle stakes
B = blend.reshape(E, 10)
emean = B.mean(1)
def event_auc(agg): return AUC(hc, agg)
print(f'(b) event has-click AUC of blend event-mean {event_auc(emean):.5f}, event-max {event_auc(B.max(1)):.5f}')
# has-click oracle: multiply rank by the oracle indicator (rows of no-click events to the bottom, order kept)
s_hc = (B + 10 * hc[:, None]).ravel()
# within oracle: in click events put the clicked row at the event max, keep event mean
s_wi = B.copy(); top = B.max(1)
for e in np.where(hc == 1)[0]:
    j = np.argmax(Y[e]); s_wi[e, j] = top[e] + 1e-6
print(f'    oracle has-click {AUC(y, s_hc):.5f} (+{AUC(y, s_hc)-AUC(y, blend):.5f}); oracle within {AUC(y, s_wi.ravel()):.5f} '
      f'(+{AUC(y, s_wi.ravel())-AUC(y, blend):.5f}); both {AUC(y, (s_wi + 10*hc[:, None]).ravel()):.5f}')
# partial has-click oracles: only push down no-click events (keep click events' relative order) = same as above; and
# "half" oracle: shrink the blend event-mean toward the oracle by 50%
s_half = (B - emean[:, None] + 0.5 * emean[:, None] + 0.5 * hc[:, None]).ravel()
print(f'    half-way has-click oracle (event mean -> 0.5*mean + 0.5*oracle) {AUC(y, s_half):.5f}')

# (c) per family: has-click AUC of aggregators and within AUC
print('(c) per family: global | within-event AUC | has-click AUC of event mean / max / logsumexp(probit) / top-gap')
rows = {}
for k in list(W0) + ['blend']:
    s = blend if k == 'blend' else fam[k]
    S = s.reshape(E, 10); zz = norm.ppf(np.clip(S, 1e-6, 1 - 1e-6))
    m, mx, lse = S.mean(1), S.max(1), logsumexp(zz, axis=1)
    srt = np.sort(S, 1); gap = srt[:, -1] - srt[:, -2]
    rows[k] = (m, mx, lse, gap)
    print(f'    {k:22s} {AUC(y, s):.5f} | {within_auc(s):.5f} | {event_auc(m):.5f} {event_auc(mx):.5f} {event_auc(lse):.5f} {event_auc(gap):.5f}')
# agreement between families at event level
ks = list(W0)
M = np.column_stack([rankdata(rows[k][0]) for k in ks])
C = np.corrcoef(M.T)
print('    event-mean Spearman: min off-diagonal %.4f (pairs < 0.97: %s)' % (
    C[~np.eye(len(ks), dtype=bool)].min(), [(ks[i], ks[j], round(C[i, j], 4)) for i in range(len(ks)) for j in range(i + 1, len(ks)) if C[i, j] < 0.97]))

# (d) two-component blend: event component = greedy over family event means; within component = greedy over family
#     centered ranks; final = probit(event comp rank) scaled + within comp. Cross-fit on event halves.
rng = np.random.default_rng(0)
def caruana_rows(X, yy, steps=24):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        best = max(range(X.shape[1]), key=lambda j: AUC(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt / cnt.sum()
Xev = np.column_stack([rankdata(rows[k][0]) / E for k in ks])           # event-level, E x F
Xwi = np.column_stack([(fam[k].reshape(E, 10) - fam[k].reshape(E, 10).mean(1, keepdims=True)).ravel() for k in ks])
w0 = np.array([W0[k] for k in ks], float); w0 /= w0.sum()
print('(d) two-component blend, 2-fold by event x 3 repeats; deltas vs the fixed-weight blend on the held-out half')
d_two, d_ev, d_wi = [], [], []
for rep in range(3):
    perm = rng.permutation(E); halves = [perm[: E // 2], perm[E // 2:]]
    for f in range(2):
        tr, te = halves[f], halves[1 - f]
        # event component greedy on train half (has-click target)
        we = caruana_rows(Xev[tr], hc[tr])
        # within component greedy on click events of the train half, target = row label, score = centered rank
        trc = tr[hc[tr] == 1]; ridx = (trc[:, None] * 10 + np.arange(10)).ravel()
        ww = caruana_rows(Xwi[ridx], y[ridx])
        def combo(we_, ww_, gam, idx):
            ridx_ = (idx[:, None] * 10 + np.arange(10)).ravel()
            ecomp = rankdata(Xev[idx] @ we_) / len(idx)
            return np.repeat(ecomp, 10) + gam * (Xwi[ridx_] @ ww_)
        ridx_te = (te[:, None] * 10 + np.arange(10)).ravel()
        base_te = AUC(y[ridx_te], blend[ridx_te])
        # pick gamma on the train half
        ridx_tr = (tr[:, None] * 10 + np.arange(10)).ravel()
        gams = [0.5, 0.75, 1, 1.25, 1.5, 2, 3]
        g_two = max(gams, key=lambda g: AUC(y[ridx_tr], combo(we, ww, g, tr)))
        g_ev = max(gams, key=lambda g: AUC(y[ridx_tr], combo(we, w0, g, tr)))
        g_wi = max(gams, key=lambda g: AUC(y[ridx_tr], combo(w0, ww, g, tr)))
        g_b = max(gams, key=lambda g: AUC(y[ridx_tr], combo(w0, w0, g, tr)))
        a_two = AUC(y[ridx_te], combo(we, ww, g_two, te)); a_ev = AUC(y[ridx_te], combo(we, w0, g_ev, te))
        a_wi = AUC(y[ridx_te], combo(w0, ww, g_wi, te)); a_b = AUC(y[ridx_te], combo(w0, w0, g_b, te))
        d_two.append(a_two - base_te); d_ev.append(a_ev - base_te); d_wi.append(a_wi - base_te)
        print(f'    rep{rep} fold{f}: base {base_te:.5f} | both comps {a_two-base_te:+.5f} (g={g_two}) | event comp only {a_ev-base_te:+.5f} (g={g_ev}) | '
              f'within comp only {a_wi-base_te:+.5f} (g={g_wi}) | same weights re-scaled {a_b-base_te:+.5f} (g={g_b})')
        print(f'        event weights {dict(zip(ks, np.round(we, 2)))}')
        print(f'        within weights {dict(zip(ks, np.round(ww, 2)))}')
print(f'    mean delta: both {np.mean(d_two):+.5f}  event-only {np.mean(d_ev):+.5f}  within-only {np.mean(d_wi):+.5f}')

# (e) scale between within-centered and event-mean part of the blend rank, full-val scan (1 parameter, report curve)
cen = (B - emean[:, None]).ravel(); em = np.repeat(emean, 10)
print('(e) blend = event_mean + g * within_centered; AUC by g (g=1 is the blend itself):')
print('    ' + '  '.join(f'g={g}: {AUC(y, em + g*cen):.5f}' for g in [0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0]))
# same for the probit version
pb = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6)).reshape(E, 10); pm = pb.mean(1, keepdims=True)
print('    probit: ' + '  '.join(f'g={g}: {AUC(y, (pm + g*(pb-pm)).ravel()):.5f}' for g in [0.8, 0.9, 1.0, 1.1, 1.25, 1.5]))
print(f'done [{time.time()-t0:.0f}s]')
