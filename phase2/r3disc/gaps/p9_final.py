"""Probe 9: shortlist of warm rules across regimes (realised round 2; emulations T = 1..4) + where the points are in the emulated regime."""
import pickle
from cand import *
from rules import *
h2h = lambda F: c(F, 'h2h_w') - c(F, 'h2h_l')
SL = {
 'mode2': lambda F: c(F, 'n') + tie(F),
 'A  n - 0.1*miss': lambda F: c(F, 'n') - 0.1 * c(F, 'miss') + tie(F),
 'A2 n - 0.2*miss': lambda F: c(F, 'n') - 0.2 * c(F, 'miss') + tie(F),
 'B  n + h2h': lambda F: c(F, 'n') + h2h(F) + tie(F),
 'C  n/(1+0.25*since)': lambda F: c(F, 'n') / (1 + 0.25 * c(F, 'since')) + tie(F),
 'D  (n - 0.1*miss)/(1+0.1*since)': lambda F: np.where(c(F, 'n') - 0.1 * c(F, 'miss') > 0, (c(F, 'n') - 0.1 * c(F, 'miss')) / (1 + 0.1 * c(F, 'since')), c(F, 'n') - 0.1 * c(F, 'miss')) + tie(F),
 'E  n + h2h - 0.1*miss': lambda F: c(F, 'n') + h2h(F) - 0.1 * c(F, 'miss') + tie(F),
 'F  n + 0.5*h2h - 0.1*miss': lambda F: c(F, 'n') + 0.5 * h2h(F) - 0.1 * c(F, 'miss') + tie(F),
 'G  (n + h2h)/(1+0.1*since)': lambda F: (c(F, 'n') + h2h(F)) / (1 + 0.1 * c(F, 'since')) + tie(F),
 'H  (n + h2h - 0.1*miss)/(1+0.1*since)': lambda F: np.where(c(F, 'n') + h2h(F) - 0.1 * c(F, 'miss') > 0, (c(F, 'n') + h2h(F) - 0.1 * c(F, 'miss')) / (1 + 0.1 * c(F, 'since')), c(F, 'n') + h2h(F) - 0.1 * c(F, 'miss')) + tie(F),
 'I  n - 0.1*skips - 0.05*blank': lambda F: c(F, 'n') - 0.1 * c(F, 'skips') - 0.05 * c(F, 'blank') + tie(F),
 'J  n - 0.25*skips': lambda F: c(F, 'n') - 0.25 * c(F, 'skips') + tie(F),
 'K  n + h2h - 0.25*skips': lambda F: c(F, 'n') + h2h(F) - 0.25 * c(F, 'skips') + tie(F),
}
summ = collections.defaultdict(dict)
for tag, fn in [('realised', 'rs_r2.pkl')] + [(f'emu T={T}', f'rs_emu{T}.pkl') for T in (1, 2, 3, 4)]:
    RS = pickle.load(open(f'{HERE}/{fn}', 'rb'))
    warm = np.array([r['seg'] == 'warm' for r in RS]); half = np.array([r['half'] for r in RS]); B = Boot(np.array([r['user'] for r in RS]))
    base = evaluate(RS, mk(SL['mode2']), mask=warm)
    print(f'\n=== {tag}: warm clicked rows {warm.sum()} of {len(RS)}; mode2 on {base["on"]:.1f}% LB {base["lb"]:.2f}')
    for nm, sc in SL.items():
        p = mk(sc); e = evaluate(RS, p, mask=warm); dpt, dse = B.diff(e['wv'], base['wv'], warm)
        dif = np.array([bool(warm[k]) and p(r) != r['mode'] for k, r in enumerate(RS)]); don = dif & (e['ov'] == 1); doff = dif & (e['ov'] == 0)
        wr = e['wv'][don].mean() if don.sum() else 0; est = dpt + 0.8 * wr * doff.sum() / warm.sum() * 100
        d0 = (e['wv'] - base['wv'])[warm & (half == 0)].mean() * 100; d1 = (e['wv'] - base['wv'])[warm & (half == 1)].mean() * 100
        summ[nm][tag] = (dpt, dse, est)
        print(f'{nm:>40} on {e["on"]:5.1f} LB {e["lb"]:6.2f} dLB {dpt:+5.2f} ({dse:.2f}) halves {d0:+5.2f}/{d1:+5.2f} EST {est:+5.2f} differs {dif.sum() / warm.sum() * 100:4.1f}% on {don.sum() / max(dif.sum(), 1) * 100:5.1f}%: {wr * 100:4.1f} vs {base["wv"][don].mean() * 100 if don.sum() else 0:4.1f}')
    if tag != 'realised':
        # where are the points in this regime
        rows = []
        for k, r in enumerate(RS):
            if not warm[k]: continue
            F = r['F']; n = F[:, fi['n']]; srt = np.sort(n[n > 0])[::-1]; w = r['win']
            cls = 'mode' if w == r['mode'] else ('other past click' if (w in r['cands'] and n[r['cands'].index(w)] > 0) else ('seen, never clicked' if w in r['cands'] else 'never shown to user'))
            rows.append((cls, min(int(srt[0] - (srt[1] if len(srt) > 1 else 0)), 5), r['mode'] in r['slate'], len(r['slate'])))
        X = pd.DataFrame(rows, columns=['cls', 'margin', 'mode_on', 'ns'])
        print('   winner class %:', (X.cls.value_counts(normalize=True) * 100).round(1).to_dict())
        print('   by top-click margin: share %, mode win %:', {m: (round(len(g) / len(X) * 100, 1), round((g.cls == 'mode').mean() * 100, 1)) for m, g in X.groupby('margin')})
print('\n=== SUMMARY dLB (se) [EST] vs mode2, warm rows; EST values off-slate picks at 0.8 x the win rate of differing on-slate picks')
tags = ['realised', 'emu T=1', 'emu T=2', 'emu T=3', 'emu T=4']
print(f'{"rule":>40} ' + ' '.join(f'{t:>22}' for t in tags))
for nm in SL:
    print(f'{nm:>40} ' + ' '.join(f'{summ[nm][t][0]:+5.2f} ({summ[nm][t][1]:.2f}) [{summ[nm][t][2]:+5.2f}]' for t in tags))
