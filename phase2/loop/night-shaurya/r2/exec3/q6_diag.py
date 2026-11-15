"""Orchestrator diagnostic (REPORTED, not deciding): split by row time since round start; m0.15 vs #152 early rule."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r2/exec3")
import score_warm as sw
pd.set_option('display.width', 250)
src = open(r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r2/exec3/q6.py").read().split("cols =")[0]
exec(src)
D = sw.data(); w = D['warm']
T0 = int(pd.read_parquet('C:/ta/data/r2in/x_pred.parquet').timestamp.min())
print('T0', T0, 'R2_START', sw.R2_START)
early = (w.timestamp < T0 + 36 * 3600).to_numpy()
def e152(h, ts, valid): return make(0.2 if ts < T0 + 36 * 3600 else 0.1)(h, ts, valid)
P = {k: np.array(sw.picks(f, w), object) for k, f in [('m0.15', make(0.15)), ('m0.20', make(0.2)), ('e152', e152)]}
cols = ['rows', 'differ', 'onslate', 'LB', 'LB_ref', 'dLB', 'seLB', 'z', 'h2h_n', 'h2h_d', 'se_h2h']
out = {}
for k in ['m0.15', 'm0.20', 'e152']:
    for nm, msk in [('0-36h', early), ('36h+', ~early), ('all', early | ~early)]:
        out[f'{k} vs m0.10 {nm}'] = sw.compare(w[msk].reset_index(drop=True), list(P[k][msk]))
w2 = w.copy(); w2['ref'] = P['e152']
for nm, msk in [('0-36h', early), ('36h+', ~early), ('all', early | ~early)]:
    out[f'm0.15 vs e152 {nm}'] = sw.compare(w2[msk].reset_index(drop=True), list(P['m0.15'][msk]))
print(pd.DataFrame(out).T.round(3)[cols].to_string())
print('total_realised e152', round(sw.total_realised(e152)['total'], 3))
