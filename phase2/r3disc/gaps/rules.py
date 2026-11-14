"""Hand rules over the candidate feature table (scores; argmax over the user's valid past clicks)."""
import numpy as np
from cand import FEATS
fi = {f: k for k, f in enumerate(FEATS)}
c = lambda F, f: F[:, fi[f]]
tie = lambda F: -1e-4 * c(F, 'age_last')


def mk(score, past_only=True):
    def pick(r):
        F = r['F']
        if not len(F): return None
        s = score(F)
        if past_only: s = np.where(F[:, fi['n']] > 0, s, -1e9)
        return r['cands'][int(np.argmax(s))]
    return pick


def all_rules():
    rules = {
        'mode2 (n, recent)': lambda F: c(F, 'n') + tie(F),
        'most recent': lambda F: -c(F, 'age_last'),
        'rate n/shows': lambda F: c(F, 'rate') + 1e-3 * c(F, 'n'),
    }
    for a, b in [(0.5, 2), (1, 4), (1, 8), (0, 1), (0, 2), (0, 4), (0, 8)]:
        rules[f'beta (n+{a})/(shows+{b})'] = lambda F, a=a, b=b: (c(F, 'n') + a) / (c(F, 'shows') + b) + tie(F)
    for lam in [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        rules[f'n - {lam}*miss'] = lambda F, lam=lam: c(F, 'n') - lam * c(F, 'miss') + tie(F)
    for lam in [0.25, 0.5, 1.0]:
        rules[f'n - {lam}*skips'] = lambda F, lam=lam: c(F, 'n') - lam * c(F, 'skips') + tie(F)
        rules[f'n - {lam}*blank'] = lambda F, lam=lam: c(F, 'n') - lam * c(F, 'blank') + tie(F)
        rules[f'n - {lam}*since'] = lambda F, lam=lam: c(F, 'n') - lam * c(F, 'since') + tie(F)
    for k in [0.1, 0.25, 0.5, 1.0]:
        rules[f'n/(1+{k}*since)'] = lambda F, k=k: c(F, 'n') / (1 + k * c(F, 'since')) + tie(F)
    for w in [0.5, 1.5, 2, 3, 5]:
        rules[f'n_old + {w}*n_lastround'] = lambda F, w=w: c(F, 'n_old') + w * c(F, 'n_last') + tie(F)
    rules['h2h: n + (beat-lost vs mode)'] = lambda F: c(F, 'n') + (c(F, 'h2h_w') - c(F, 'h2h_l')) + tie(F)
    rules['h2h: n + 2(beat-lost vs mode)'] = lambda F: c(F, 'n') + 2 * (c(F, 'h2h_w') - c(F, 'h2h_l')) + tie(F)
    rules['n_big (pooled-slate clicks)'] = lambda F: c(F, 'n_big') + 0.01 * c(F, 'n') + tie(F)
    rules['since==0 first, then n'] = lambda F: 100 * (c(F, 'since') == 0) + c(F, 'n') + tie(F)
    for hl in [0.5, 1, 2, 4]:
        rules[f'n*0.5^(age_last/{hl}d)'] = lambda F, hl=hl: c(F, 'n') * 0.5 ** (c(F, 'age_last') / hl)
    return rules


def report(RS, rules, B, mask, half, base_name='mode2 (n, recent)', title=''):
    from cand import evaluate
    base = evaluate(RS, mk(rules[base_name]), mask=mask)
    print(f'{title} rows {mask.sum()}; base {base_name}: on {base["on"]:.1f}%  LB {base["lb"]:.2f}. dLB = rule LB - base LB in points of this subset (off-slate = loss)')
    print(f'{"rule":>32} {"on%":>6} {"win|on":>7} {"LB":>6} {"dLB":>6} {"se":>5} {"dLB h0":>7} {"dLB h1":>7} {"differs%":>8}  where differs: on-slate%, rule vs base win on those')
    out = {}
    for nm, sc in rules.items():
        p = mk(sc); e = evaluate(RS, p, mask=mask); out[nm] = e
        dpt, dse = B.diff(e['wv'], base['wv'], mask)
        d0 = (e['wv'] - base['wv'])[mask & (half == 0)].mean() * 100; d1 = (e['wv'] - base['wv'])[mask & (half == 1)].mean() * 100
        dif = np.array([bool(mask[k]) and p(r) != r['mode'] for k, r in enumerate(RS)])
        don = dif & (e['ov'] == 1)
        print(f'{nm:>32} {e["on"]:6.1f} {e["win_on"]:7.2f} {e["lb"]:6.2f} {dpt:+6.2f} {dse:5.2f} {d0:+7.2f} {d1:+7.2f} {dif.sum() / max(mask.sum(), 1) * 100:8.1f}   '
              f'on {don.sum() / max(dif.sum(), 1) * 100:5.1f}%  rule {e["wv"][don].mean() * 100 if don.sum() else 0:5.1f} vs base {base["wv"][don].mean() * 100 if don.sum() else 0:5.1f}')
    return out
