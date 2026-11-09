# R30 R25 robustness: R6 held-out NLL harness at cutoff CUT (env; events = first per user in [CUT, CUT + 3 d), history < CUT),
# R25 = unit(w * R18g + (1 - w) * (s * align(sALS16) + (1 - s) * align(l1PQ))), align as box/r25_build.py (lstsq onto R18g
# on items with >= 10 click cells < CUT). Grid over w and s; optional SKW member (R22 SKW arm) added with weight x.
#   CUT=1737590400 R18G=... SALS=... L1PQ=... [SKW=...] python tools/loop/mg_r30_grid.py
import os, sys, numpy as np
sys.argv = sys.argv[:1]
src = open('tools/loop/mg_r8_eval.py', encoding='utf-8').read().split('V0 = g[\'V\']')[0]
exec(compile(src, 'mg_r8_eval_prefix', 'exec'))
C4c = g['C4']
_k = np.union1d(np.unique(g['hu'][g['ok']] * 50000 + g['hitem'][g['ok']]),
                np.unique(np.repeat(g['eu'][g['pre']], 10)[g['Y'][g['pre']].ravel()] * 50000 + g['C'][g['pre']][g['Y'][g['pre']]]))
ncell = np.bincount(_k % 50000, minlength=50000)     # distinct (user, item) click cells < CUT, exactly as box/r25_build.py
gq = ncell >= 10
def L(p):
    if p.endswith('.npz'):
        z = np.load(p); return unit(z['V' if 'V' in z.files else 'Q'].astype(np.float64))
    return unit(np.load(p).astype(np.float64))
S = L(os.environ['R18G']); A1 = L(os.environ['SALS']); A2 = L(os.environ['L1PQ'])
al = lambda Q: unit(Q @ np.linalg.lstsq(Q[gq], S[gq], rcond=None)[0])
A1a, A2a = al(A1), al(A2)
log(f'R30 cut {C4c}: align items {gq.sum():,}')
V0 = g['V']; base.update(run('production sphfit at this cut', V0, V0))
run('R18g alone', S, S)
def mix(w, s, x=0.0, K=None):
    V = w * S + (1 - w) * (s * A1a + (1 - s) * A2a)
    if K is not None and x > 0: V = (1 - x) * V + x * K
    return unit(V)
run('R25 shipped w0.65 s0.25', *(2 * [mix(0.65, 0.25)]))
for w in (0.5, 0.6, 0.7, 0.8):
    run(f'R25 w{w} s0.25', *(2 * [mix(w, 0.25)]))
for s_ in (0.0, 0.5, 1.0):
    run(f'R25 w0.65 s{s_}', *(2 * [mix(0.65, s_)]))
if os.environ.get('SKW'):
    Kv = al(L(os.environ['SKW']))
    for x in (0.1, 0.2, 0.35):
        run(f'R25 + SKW x{x}', *(2 * [mix(0.65, 0.25, x, Kv)]))
log('done')
