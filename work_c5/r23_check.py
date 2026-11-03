import os, numpy as np, torch
os.environ.update(BURN='0', STEPS='0')
src = open('tools/loop/mg_r23_langevin.py', encoding='utf-8').read().split("SU, SV = [], []")[0]
g = {}; exec(compile(src, 'r23', 'exec'), g)
logpost, XU, XV, Ut, Vt, U0, V0 = (g[k] for k in 'logpost XU XV Ut Vt U0 V0'.split())
def ll_at(U, V):
    with torch.no_grad():
        XU.copy_(torch.as_tensor((U * np.sqrt(8)).astype(np.float32))); XV.copy_(torch.as_tensor((V * np.sqrt(8)).astype(np.float32)))
        lp, ll = logpost(); return float(ll)
print('loglik at sphfit init :', ll_at(U0, V0))
print('loglik at TRUE U,V    :', ll_at(Ut.astype(np.float64), Vt.astype(np.float64)))
Ur = g['unit'](g['user_sum'](g['key'] // g['NI'], g['key'] % g['NI'], Vt.astype(np.float64)))
print('loglik at true V, Rocchio U:', ll_at(Ur, Vt.astype(np.float64)))
