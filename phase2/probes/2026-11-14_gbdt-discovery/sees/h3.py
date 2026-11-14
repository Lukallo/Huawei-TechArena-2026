"""H3 seen-and-skipped: penalise an item the user was shown BEFORE THE CUT and did not click (serving version: only
feedback from before the held-out window). vs smoothed CTR (n=20) and vs the shipped LightGBM (dump_shipped.py)."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit('/', 1)[0]); from common import *
d = load(); e, u, t, i, y = (d[k] for k in 'eutiy'); nE, nI, nU = d['n_ev'], d['n_i'], d['n_u']
has = np.bincount(e, weights=y, minlength=nE) > 0; ev_u = np.zeros(nE, int); ev_u[e] = u
names = np.array(sorted(d['iid'], key=d['iid'].get)); unames = np.array(sorted(d['uid'], key=d['uid'].get))
def flags(tr_ev, rows):
    tr = e < tr_ev; key = u.astype(np.int64) * nI + i
    skipped = np.setdiff1d(np.unique(key[tr & (y == 0)]), np.unique(key[tr & (y == 1)]))   # shown, never clicked
    return np.isin(key[rows], skipped)
def ctr(tr_ev, pn=20):
    m = e < tr_ev; imp = np.bincount(i[m], minlength=nI); clk = np.bincount(i[m], weights=y[m], minlength=nI)
    return (clk + pn * clk.sum() / imp.sum()) / (imp + pn)
def shipped(path, rows):
    z = np.load(path); S, P = z['S'], z['P']; it = z['items']; us = z['user']; ts = z['ts']
    look = {(us[r], int(ts[r]), it[S[r, c]]): P[r, c] for r in range(len(S)) for c in range(S.shape[1]) if S[r, c] >= 0}
    p = np.array([look[(unames[u[r]], int(t[r]), names[i[r]])] for r in rows]); return np.log(p / (1 - p))
def acc(s, rows): return slate_acc_per_event(s, e[rows], y[rows], np.random.default_rng(0))
def wauc(s, rows):
    """per clicked slate: share of non-clicked items scored below the clicked one (ties 0.5)"""
    ee = e[rows]; yy = y[rows]; sc = np.zeros(nE); sc[ee[yy == 1]] = s[yy == 1]; n = yy == 0
    v = (s[n] < sc[ee[n]]) + 0.5 * (s[n] == sc[ee[n]]); ue, inv = np.unique(ee[n], return_inverse=True)
    return ue, np.bincount(inv, weights=v) / np.bincount(inv)
W = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
for split, tr_ev, te_hi, inner_npz, test_npz in (('S1', int(nE * 0.8), nE, 'shipped_064.npz', 'shipped_080.npz'),):
    inner = int(tr_ev * 0.8); here = __file__.rsplit('/', 1)[0] + '/'
    ri = np.flatnonzero((e >= inner) & (e < tr_ev) & has[e]); rt = np.flatnonzero((e >= tr_ev) & (e < te_hi) & has[e])
    fi, ft = flags(inner, ri), flags(tr_ev, rt)
    print(f'{split}: test rows {len(rt)}, flagged {ft.sum()} ({ft.mean():.3%}); clicked among flagged {y[rt][ft].mean():.3f} vs unflagged {y[rt][~ft].mean():.3f}; slates with a flag {len(np.unique(e[rt][ft]))}')
    for base_name, bi, bt in (('ctr20', np.log(ctr(inner)[i[ri]]), np.log(ctr(tr_ev)[i[rt]])), ('shippedLGB', shipped(here + inner_npz, ri), shipped(here + test_npz, rt))):
        w = max(W, key=lambda w: wauc(bi - w * fi, ri)[1].mean()); print(f' base {base_name}: inner wAUC by w', {w_: round(wauc(bi - w_ * fi, ri)[1].mean(), 4) for w_ in [0] + W}, 'chosen', w)
        ee, hb = acc(bt, rt); uu = ev_u[ee]; print(f'  base slate_acc {hb.mean():.4f} +- {boot_se(hb, uu):.4f}; base wAUC {wauc(bt, rt)[1].mean():.4f}')
        for nm, f in (('H3', ft), ('H3 flag permuted', np.random.default_rng(3).permutation(ft))):
            _, h = acc(bt - w * f, rt); dl = h - hb; ue, a1 = wauc(bt - w * f, rt); _, a0 = wauc(bt, rt); da = a1 - a0
            print(f'  {nm:<17} slate_acc {dl.mean():+.4f} +- {boot_se(dl, uu):.4f} | wAUC {da.mean():+.4f} +- {boot_se(da, ev_u[ue]):.4f}')
        aff = np.isin(e[rt], e[rt][ft]); ee2, h2 = acc(bt[aff] - w * ft[aff], rt[aff]); _, hb2 = acc(bt[aff], rt[aff])
        print(f'  affected slates only (n={len(h2)}): slate_acc {hb2.mean():.3f} -> {h2.mean():.3f} (diff {np.mean(h2 - hb2):+.3f} +- {boot_se(h2 - hb2, ev_u[ee2]):.3f})')
