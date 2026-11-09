# box4 copy of fe/evmass.py @ adarsh-p-p-pushed-that 86a77bf6 (JOB-adarsh-r8-3): local paths only.
"""Event probability-mass cap rider (FRESH_EYES_R1, hypothesis 33).
The base scores every candidate on its own, so in events where several candidates are strong the calibrated
probabilities add up to more than the single click an event can have (val: events with sum p in [0.8,1) get 0.834
clicks vs 0.858 predicted; sum p > 1 is impossible). Column (same value on the 10 rows of an event):
    S_e = sum_i iso(base_i),   col = -max(S_e - T, 0),  T = 0.7
iso = isotonic map base -> click prob. Used as a rider: probit(rank(base)) + w * z(col), w > 0 (grid picks ~0.02).
Usage:
  python fe/evmass.py val  BASE_VA.npy OUT_VA.npy                 # iso cross-fitted on two event halves of val
  python fe/evmass.py eval BASE_VA.npy BASE_EV.npy OUT_EV.npy     # iso fit on all val, applied to eval base (pool ev_rowid order)
  python fe/evmass.py d6   BASE_D6.npy OUT_D6.npy                 # rows data/r8/d6/box5_d6_rows.npy, iso cross-fitted on d6
"""
import numpy as np, sys
from scipy.stats import rankdata, norm
def prk(x):
    """probit(rank): val and eval files of one blend can come on different scales (e.g. probit vs [0,1] rank)."""
    return norm.ppf((rankdata(x)-.5)/len(x))
from sklearn.isotonic import IsotonicRegression
T=0.7
def iso_fit(b,y): return IsotonicRegression(out_of_bounds='clip',y_min=1e-4,y_max=0.98).fit(b,y)
def cross_iso(b,ev,y,seed=3):
    u,inv=np.unique(ev,return_inverse=True); h=np.random.default_rng(seed).integers(0,2,len(u))[inv]==1; p=np.zeros(len(b))
    for s in (0,1):
        m=h==s; p[~m]=iso_fit(b[m],y[m]).predict(b[~m])
    return p
def col_from_p(p,ev):
    u,inv=np.unique(ev,return_inverse=True); assert (np.bincount(inv)==10).all()
    S=np.bincount(inv,weights=p)[inv]; return (-np.maximum(S-T,0)).astype(np.float32)
if __name__=='__main__':
    z=np.load('data/train.npz'); pz=np.load('adx/pool_rg/pool_r6_rg.npz'); mode=sys.argv[1]
    if mode=='val':
        b=np.load(sys.argv[2]).astype(float); ev=z['r_ev'][pz['va_rowidx']]; y=pz['y_va'].astype(int)
        np.save(sys.argv[3],col_from_p(cross_iso(b,ev,y),ev))
    elif mode=='eval':
        bv=prk(np.load(sys.argv[2]).astype(float)); be=prk(np.load(sys.argv[3]).astype(float)); assert len(be)==len(pz['ev_rowid'])
        ez=np.load('data/eval.npz'); rid=ez['r_rowid']; o=np.argsort(rid); pos=o[np.searchsorted(rid[o],pz['ev_rowid'])]; assert (rid[pos]==pz['ev_rowid']).all()
        ev=ez['r_ev'][pos]; p=iso_fit(bv,pz['y_va'].astype(int)).predict(be)
        np.save(sys.argv[4],col_from_p(p,ev))
    elif mode=='d6':
        b=np.load(sys.argv[2]).astype(float); rows=np.load('../box4_r98/d6/box5_d6_rows.npy'); ev=z['r_ev'][rows]; y=np.load('../box4_r98/d6/box5_d6_y.npy').astype(int)
        np.save(sys.argv[3],col_from_p(cross_iso(b,ev,y),ev))
    print('saved',sys.argv[-1])
