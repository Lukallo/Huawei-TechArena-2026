"""Probe 6: per-user choice-model utilities (MNL with outside option, MAP with Gaussian prior, optional time decay).
P(click c | slate S) = exp(th_c) / (1 + sum_{j in S} exp(th_j)).  Pick = valid past click with the highest th.
Uses every history row: clicked slates (winner vs losers), and no-click slates (all shown items lose to 'nothing')."""
import pickle, sys, itertools
from cand import *
from rules import *
d = load(); R = d['R']; FB = d['FB']
ev2 = [(r.user_id, r.timestamp, r.items, r.clicked if isinstance(r.clicked, str) else None) for r in R.itertuples()]


def fit_user(ev, hist_end, mu, s2, hl, blank_w=1.0, iters=25):
    items = sorted({i for _, its, _ in ev for i in its}); ix = {i: k for k, i in enumerate(items)}
    K = len(items); E = len(ev)
    M = np.zeros((E, K)); Y = np.zeros((E, K)); w = np.ones(E)
    for e, (ts, its, c) in enumerate(ev):
        M[e, [ix[i] for i in its]] = 1
        if isinstance(c, str): Y[e, ix[c]] = 1
        else: w[e] = blank_w
        if hl: w[e] *= 0.5 ** ((hist_end - ts) / DAY / hl)
    th = np.full(K, float(mu)); nw = (w[:, None] * Y).sum(0)
    for _ in range(iters):
        ex = M * np.exp(th)[None, :]; den = 1 + ex.sum(1, keepdims=True); P = ex / den
        g = nw - (w[:, None] * P).sum(0) - (th - mu) / s2
        Hm = -(P * w[:, None]).T @ P; Hm[np.diag_indices(K)] += (w[:, None] * P).sum(0) + 1 / s2     # negative Hessian (PD)
        step = np.linalg.solve(Hm, g); th = th + np.clip(step, -2, 2)
        if np.abs(step).max() < 1e-5: break
    return dict(zip(items, th))


def run(hist, hist_end, RS, grid, title, select=None):
    ue = collections.defaultdict(list)
    for u, ts, items, c in hist: ue[u].append((ts, items, c))
    warm = np.array([r['seg'] == 'warm' for r in RS]); half = np.array([r['half'] for r in RS]); B = Boot(np.array([r['user'] for r in RS]))
    RL = all_rules(); base = evaluate(RS, mk(RL['mode2 (n, recent)']), mask=warm)
    users = sorted({r['user'] for k, r in enumerate(RS) if warm[k]})
    print(f'\n=== {title}: warm rows {warm.sum()}, mode2 LB {base["lb"]:.2f} (on {base["on"]:.1f}%)')
    print(f'{"params (mu, s2, half-life d, blank w)":>40} {"on%":>6} {"win|on":>7} {"LB":>6} {"dLB":>6} {"se":>5} {"dLB h0":>7} {"dLB h1":>7} {"differs%":>8}  differing & on-slate: rule vs mode')
    res = {}
    for prm in grid:
        TH = {u: fit_user(ue[u], hist_end, *prm) for u in users}
        def pick(r, TH=TH):
            th = TH[r['user']]; F = r['F']
            s = np.array([th[i] for i in r['cands']]); s = np.where(F[:, fi['n']] > 0, s, -1e9)
            return r['cands'][int(np.argmax(s))]
        e = evaluate(RS, pick, mask=warm); dpt, dse = B.diff(e['wv'], base['wv'], warm)
        d0 = (e['wv'] - base['wv'])[warm & (half == 0)].mean() * 100; d1 = (e['wv'] - base['wv'])[warm & (half == 1)].mean() * 100
        dif = np.array([bool(warm[k]) and pick(r) != r['mode'] for k, r in enumerate(RS)]); don = dif & (e['ov'] == 1)
        print(f'{str(prm):>40} {e["on"]:6.1f} {e["win_on"]:7.2f} {e["lb"]:6.2f} {dpt:+6.2f} {dse:5.2f} {d0:+7.2f} {d1:+7.2f} {dif.sum() / warm.sum() * 100:8.1f}   '
              f'on {don.sum() / max(dif.sum(), 1) * 100:5.1f}%  {e["wv"][don].mean() * 100:5.1f} vs {base["wv"][don].mean() * 100:5.1f}', flush=True)
        res[prm] = (dpt, d0, d1)
    return res


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'r2'
    grid = [(mu, s2, hl, bw) for mu in (-2.0, -3.0) for s2 in (1.0, 4.0) for hl in (0, 6) for bw in (1.0,)]
    grid += [(-2.0, 4.0, 0, 0.5), (-2.0, 4.0, 0, 0.0), (-2.0, 16.0, 0, 1.0), (-1.0, 4.0, 0, 1.0), (-2.0, 4.0, 3, 1.0), (-2.0, 4.0, 12, 1.0)]
    if len(sys.argv) > 2: grid = [tuple(float(x) for x in g.split(',')) for g in sys.argv[2].split(';')]
    if which == 'r2':
        run(FB, W0, pickle.load(open(f'{HERE}/rs_r2.pkl', 'rb')), grid, 'REALISED round 2, history = feedback')
    else:
        for T in [int(x) for x in which.split(',')]:
            cut = W0 + T * DAY
            hist = sorted(FB + [e for e in ev2 if e[1] < cut], key=lambda e: e[1])
            run(hist, cut, pickle.load(open(f'{HERE}/rs_emu{T}.pkl', 'rb')), grid, f'EMULATION T = day {T}')
