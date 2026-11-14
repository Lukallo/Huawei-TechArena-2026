# Scores every policy in picks_T*.pkl against a base policy (mode4 and mode2): on-slate share, on-slate score, LB,
# head-to-head (both on the real slate, picks differ), calibrated EST (on-slate exact; off-slate = c_class * p, p from the
# mode-4 model [EST4] or from the rollout's own greedy score table [ESTR]); user-bootstrap SEs; user halves md5 % 2.
import sys, pickle, hashlib, numpy as np, pandas as pd
COFF = dict(past=0.92, never=0.80, shown=0.60)
rng = np.random.default_rng(5)


def table(D, name, rows):
    res, lab, p4, pR = D['res'], D['lab'], D['p4'], D['pR']
    out = []
    for r in rows:
        it = res[name].get(r); sl, c, u, ours = lab[r]
        on = it in sl; y = float(it == c)
        p, cls = p4.get((r, it), (np.nan, 'never')); pr = pR.get((r, it), np.nan)
        out.append((r, u, it, on, y, y if on else COFF[cls] * p, y if on else COFF[cls] * pr, cls, it == ours))
    return pd.DataFrame(out, columns=['rowid', 'user', 'item', 'on', 'y', 'est4', 'estR', 'cls', 'io']).set_index('rowid')


def compare(a, b, B=300):
    j = a.join(b.add_suffix('_b')); j['half'] = j.user.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2)
    both = j.on & j.on_b & (j.item != j.item_b)
    j['dl'] = j.y - j.y_b; j['d4'] = j.est4 - j.est4_b; j['dR'] = j.estR.fillna(j.est4) - j.estR_b.fillna(j.est4_b)
    j['dh'] = np.where(both, j.dl, 0); j['nb'] = both.astype(float); j['n'] = 1.0

    def stats(x):
        g = x.groupby('user')[['dl', 'd4', 'dR', 'dh', 'nb', 'n']].sum().values
        f = lambda s: np.array([s[0] / s[5], s[1] / s[5], s[2] / s[5], s[3] / max(s[4], 1)]) * 100
        est = f(g.sum(0)); se = np.array([f(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]).std(0)
        return est, se, int(x.nb.sum())
    o = {}
    for nm, x in [('all', j), ('h0', j[j.half == 0]), ('h1', j[j.half == 1])]:
        e, s, n = stats(x)
        o[nm] = 'dLB %+.2f(%.2f) dEST4 %+.2f(%.2f) dESTR %+.2f(%.2f) h2h n=%d %+.1f(%.1f)' % (e[0], s[0], e[1], s[1], e[2], s[2], n, e[3], s[3])
    return o


if __name__ == '__main__':
    tag = sys.argv[2] if len(sys.argv) > 2 else ''
    only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    for T in sys.argv[1].split(','):
        D = pickle.load(open(f'picks{tag}_T{T}.pkl', 'rb')); res = D['res']
        rows = sorted(r for r in D['lab'] if r in res['mode2'] and all(r in res[k] for k in res))
        print(f'=== T={T} warm clicked rows {len(rows)} (of {sum(r in res["mode2"] for r in D["lab"])} mode-2 rows)')
        tabs = {k: table(D, k, rows) for k in res}
        for k, t in tabs.items():
            print('%-12s onslate %.1f os_score %.2f LB %.2f EST4 %.2f ESTR %.2f nanp4 %.1f%% | differs from mode4 %.1f%% mode2 %.1f%%' % (
                k, t.on.mean() * 100, t.y.sum() / t.on.sum() * 100, t.y.mean() * 100, t.est4.mean() * 100, t.estR.fillna(t.est4).mean() * 100,
                t.est4.isna().mean() * 100, (t.item != tabs['mode4'].item).mean() * 100, (t.item != tabs['mode2'].item).mean() * 100))
        for base in ['mode4', 'mode2', 'frozen', 'frozen_cond']:
            if base not in tabs: continue
            for k in tabs:
                if k == base or (only and k not in only): continue
                o = compare(tabs[k], tabs[base])
                print(f'{k} vs {base}:'); [print('    %-3s %s' % (h, v)) for h, v in o.items()]
