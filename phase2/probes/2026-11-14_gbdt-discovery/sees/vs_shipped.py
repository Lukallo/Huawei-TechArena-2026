"""Paired S1 comparison on the same 2,831 one-click test slates: item-only scores vs the shipped LightGBM."""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import h3
from h3 import *
here = __file__.rsplit('/', 1)[0] + '/'; tr_ev = int(nE * 0.8); rt = np.flatnonzero((e >= tr_ev) & has[e])
lg = shipped(here + 'shipped_080.npz', rt); z = np.load(here + 'h1_appeal_S1.npz')
ee, hb = acc(lg, rt); uu = ev_u[ee]; ue, a0 = wauc(lg, rt)
print(f'shipped LGB slate_acc {hb.mean():.4f} wAUC {a0.mean():.4f}')
for nm, s in (('smoothed CTR n=20', np.log(ctr(tr_ev)[i[rt]])), ('H1 appeal C', z['a'][i[rt]]), ('H1 appeal A', z['aA'][i[rt]])):
    _, h = acc(s, rt); _, a1 = wauc(s, rt)
    print(f'{nm:<18} slate_acc {h.mean():.4f} | minus shipped: slate_acc {np.mean(h - hb):+.4f} +- {boot_se(h - hb, uu):.4f}, wAUC {np.mean(a1 - a0):+.4f} +- {boot_se(a1 - a0, ev_u[ue]):.4f}')
