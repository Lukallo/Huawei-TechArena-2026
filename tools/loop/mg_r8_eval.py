# R8 evaluation: the R6 held-out 11-way NLL harness (mg_r6_forms.py, users = form (a) mean direction), item side varied.
# Each arm file gives item vectors: history side = unit rows (user direction), candidate side = rows AS STORED (a norm is a
# per-item sharpness). '<user>|<cand>' gives separate history / candidate files (bilinear arm). Reported twice: plain (a),
# and (a) + production-like item terms (evidence sharpness a + b log1p(n_i), item intercept) = the bar that matters.
#   python -P tools/loop/mg_r8_eval.py work_c5/r8_x.npy ...
import os, sys, numpy as np
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
src = open('tools/loop/mg_r6_forms.py', encoding='utf-8').read().split('RES = {}')[0]
g = {'__name__': 'r8'}; exec(compile(src, 'mg_r6_forms_prefix', 'exec'), g)
np_ = np; unit, fit_eval, wauc, nE, Ce, ci, ph, pe, cnt, log = (g[k] for k in 'unit fit_eval wauc nE Ce ci ph pe cnt log'.split())
C, Y, pre, ni = g['C'], g['Y'], g['pre'], g['ni']
lni = np.log1p(ni)[Ce]
pre_imp = np.bincount(C[pre].ravel(), minlength=50000).astype(float); pre_clk = np.bincount(C[pre].ravel(), weights=Y[pre].ravel(), minlength=50000)
r0i = pre_clk.sum() / pre_imp.sum(); ictr = (pre_clk + 20 * r0i) / (pre_imp + 20); lictr = np.log(ictr / (1 - ictr))[Ce]

def F_of(Vu, Vc):
    Hs = np.zeros((nE, Vu.shape[1])); np.add.at(Hs, pe, unit(Vu)[ci[ph]]); q = unit(Hs)
    return np.einsum('nkd,nd->nk', Vc[Ce], q)

def load(p):
    z = np.load(p); return (z['V'] if p.endswith('.npz') else z).astype(np.float64)

base = {}
def run(name, Vu, Vc):
    F = F_of(Vu, Vc); res = {}
    for tag, extra in (('a', None), ('a+c', [F * lni, lictr])):
        nl, th = fit_eval(F, extra); res[tag] = nl
        d = f' d {(nl - base[tag]).mean():+.5f} (SE {(nl - base[tag]).std() / np.sqrt(nE):.5f})' if base else ''
        log(f'{name:38s} [{tag:3s}] NLL {nl.mean():.5f}{d} | within AUC(f) {wauc(F):.5f}')
    return res

V0 = g['V']; base.update(run('baseline sphfit K24 (unit)', V0, V0))
for a in ARGS:
    if '|' in a:
        pu, pc = a.split('|'); run(os.path.basename(pu) + '|cand', load(pu), load(pc))
    else:
        Vx = load(a); run(os.path.basename(a), Vx, Vx)
