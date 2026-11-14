"""H1 (choice-model item appeal), H2 (NPMLE posterior), H3 (seen-and-skipped) vs smoothed item CTR. See PREREG.md.
usage: h123.py S1|S2"""
import numpy as np, sys
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit('/', 1)[0]); from common import *
split = sys.argv[1]
d = load(); e, u, t, i, y = (d[k] for k in 'eutiy'); nE, nI, nU = d['n_ev'], d['n_i'], d['n_u']
first = np.r_[True, e[1:] != e[:-1]]; ev_u = u[first]; ev_t = t[first]
k_idx = np.zeros(nE, int); cnt = np.zeros(nU, int)
for j, uu in enumerate(ev_u): k_idx[j] = cnt[uu]; cnt[uu] += 1
k_idx = np.minimum(k_idx, 19)
has = np.bincount(e, weights=y, minlength=nE) > 0
cut_ev = int(nE * 0.8) if split == 'S1' else int(np.searchsorted(ev_t, ev_t.min() + 2 * 86400))
print(f'== split {split}: train events {cut_ev}, test events {nE - cut_ev}, test clicked {int(has[cut_ev:].sum())}')

def ctr(mask, pn):
    imp = np.bincount(i[mask], minlength=nI); clk = np.bincount(i[mask], weights=y[mask], minlength=nI)
    return (clk + pn * clk.sum() / imp.sum()) / (imp + pn), imp, clk

def fit_mnl(mask, lam_a, lam_b, use_b, use_c, perm=None):
    """a_i from P(i|slate,u,k) = exp(a_i+b_u+c_k)/(1+sum_j exp(.)); events in mask only. perm: permute (u,k) across events."""
    r = np.flatnonzero(mask); ee = e[r]; ue, einv = np.unique(ee, return_inverse=True)
    eu, ek = ev_u[ue], k_idx[ue]
    if perm is not None: p = perm.permutation(len(ue)); eu, ek = eu[p], ek[p]
    ru, rk, ri, ry = eu[einv], ek[einv], i[r], y[r].astype(float); n = len(ue)
    def f(x):
        a, b, c = x[:nI], x[nI:nI + nU], x[nI + nU:]
        eta = a[ri] + (b[ru] if use_b else 0) + (c[rk] if use_c else c[0])
        ex = np.exp(eta); Z = 1 + np.bincount(einv, weights=ex, minlength=n); pr = ex / Z[einv]
        ll = (ry * eta).sum() - np.log(Z).sum(); g = ry - pr
        ga = np.bincount(ri, weights=g, minlength=nI) - lam_a * a
        gb = (np.bincount(ru, weights=g, minlength=nU) - lam_b * b) if use_b else np.zeros(nU)
        gc = np.bincount(rk, weights=g, minlength=20) if use_c else np.r_[g.sum(), np.zeros(19)]
        return -(ll - 0.5 * lam_a * (a ** 2).sum() - (0.5 * lam_b * (b ** 2).sum() if use_b else 0)), -np.r_[ga, gb, gc]
    x0 = np.zeros(nI + nU + 20); x0[nI + nU:] = -2.4
    res = minimize(f, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=300))
    return res.x[:nI]

def npmle(imp, clk, grid=np.linspace(0.002, 0.6, 150), iters=300):
    m = imp > 0; L = np.exp(clk[m, None] * np.log(grid) + (imp[m, None] - clk[m, None]) * np.log1p(-grid))
    w = np.ones(len(grid)) / len(grid)
    for _ in range(iters):
        post = L * w; post /= post.sum(1, keepdims=True); w = post.mean(0)
    Lall = np.exp(clk[:, None] * np.log(grid) + (imp[:, None] - clk[:, None]) * np.log1p(-grid)) * w
    return (Lall * grid).sum(1) / Lall.sum(1)

def acc(score_rows, rows, seed=0):
    ee, h = slate_acc_per_event(score_rows, e[rows], y[rows], np.random.default_rng(seed)); return ee, h

def run(tr_ev, te_lo, te_hi, lamA, lamB, pn_list, tag, final):
    tr = e < tr_ev; te = np.flatnonzero((e >= te_lo) & (e < te_hi) & has[e]); out = {}
    for pn in pn_list:
        c, imp, clk = ctr(tr, pn); out[f'ctr{pn}'] = acc(c[i[te]], te)
    for la in lamA:
        out[f'A_{la:g}'] = acc(fit_mnl(tr, la, 0, False, False)[i[te]], te)
        out[f'B_{la:g}'] = acc(fit_mnl(tr, la, 0, False, True)[i[te]], te)
        for lb in lamB:
            out[f'C_{la:g}_{lb:g}'] = acc(fit_mnl(tr, la, lb, True, True)[i[te]], te)
            if final: out[f'Cshuf_{la:g}_{lb:g}'] = acc(fit_mnl(tr, la, lb, True, True, perm=np.random.default_rng(1))[i[te]], te)
    c, imp, clk = ctr(tr, 20)
    out['npmle'] = acc(npmle(imp.astype(float), clk)[i[te]], te)
    if final:
        rng = np.random.default_rng(2); r = np.flatnonzero(tr); yp = np.zeros(len(e)); yp[r] = y[r][rng.permutation(len(r))]
        out['npmle_shuf'] = acc(npmle(imp.astype(float), np.bincount(i[r], weights=yp[r], minlength=nI))[i[te]], te)
    # H3: user saw the item before (any earlier event) and did not click it
    key = u * nI + i; seen = {}
    o = np.argsort(e, kind='stable'); prev_skip = np.zeros(len(e), bool)
    return out, te
    
def report(out, base, names, te):
    ee, hb = out[base]; uu = ev_u[ee]
    for nm in names:
        _, h = out[nm]; dlt = h - hb; se = boot_se(dlt, uu)
        print(f'  {nm:<14} slate_acc {h.mean():.4f} +- {boot_se(h, uu):.4f} | vs {base}: {dlt.mean():+.4f} +- {se:.4f} (z {dlt.mean() / max(se, 1e-9):+.1f})')

# inner split: choose hyper-parameters on the last 20 % of the training events
inner = int(cut_ev * 0.8); lamA, lamB, pns = [2, 5, 10, 20, 40], [0.5, 2, 8], [5, 10, 20, 50, 100]
out, te = run(inner, inner, cut_ev, lamA, lamB, pns, 'inner', False)
m = {k: v[1].mean() for k, v in out.items()}
print('inner-split slate_acc:', {k: round(v, 4) for k, v in m.items()})
best = lambda pre: max((k for k in m if k.startswith(pre)), key=lambda k: m[k])
bA, bB, bC, bP = best('A_'), best('B_'), best('C_'), best('ctr')
print('chosen on inner:', bA, bB, bC, bP)
la, lb = float(bC.split('_')[1]), float(bC.split('_')[2])
out, te = run(cut_ev, cut_ev, nE, sorted({float(bA[2:]), float(bB[2:]), la}), [lb], sorted({20, int(bP[3:])}), 'test', True)
print(f'TEST ({len(te)} rows in clicked slates):')
names = [bP, bA, bB, bC, 'Cshuf_' + bC[2:], 'npmle', 'npmle_shuf']
report(out, 'ctr20', names, te)
print(' attribution / control (paired):'); report(out, bA, [bB, bC, 'Cshuf_' + bC[2:]], te)
np.savez(__file__.rsplit('/', 1)[0] + f'/h1_appeal_{split}.npz', a=fit_mnl(e < cut_ev, la, lb, True, True), aA=fit_mnl(e < cut_ev, float(bA[2:]), 0, False, False),
         ctr=ctr(e < cut_ev, 20)[0], items=np.array(sorted(d['iid'], key=d['iid'].get)), lam=[la, lb])
