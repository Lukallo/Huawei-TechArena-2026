"""Off-slate calibration: value an off-slate alternative pick at k x (alt win rate on differing rows where both are on slate).
Prints estimated gain at k = 0.5 / 0.8 and the break-even k (gain = 0)."""
import pickle, numpy as np
S = pickle.load(open('scores.pkl', 'rb'))
for p in ['A(1,14)', 'Ag(1,14)>0.02', 'B(0.1,0.1)', 'Bg(.1,.1)>0.5']:
    out = []
    for bed, s in S.items():
        W, O = s['W'], s['O']; df = W[p + '#diff'] == 1
        both = df & (O[p] == 1) & (O['M2'] == 1); off = df & (O[p] == 0)
        if not df.sum() or not both.sum(): continue
        r = W[p][both].mean(); n = len(W['M2'])
        lb = (W[p] - W['M2']).sum()
        est = lambda k: 100 * (lb + k * r * off.sum()) / n
        ke = -lb / (r * off.sum()) if off.sum() and lb < 0 else 0.0
        out.append(f'{bed}: est0.5 {est(0.5):+.2f} est0.8 {est(0.8):+.2f} k* {ke:.2f}')
    print(p, ' | '.join(out))
