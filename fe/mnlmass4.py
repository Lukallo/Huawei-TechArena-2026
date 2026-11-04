"""col2 averaged over four MNL families: mean_k log S_mnl_k - log S_base.
  python fe/mnlmass4.py val BASE_VA OUT | eval BASE_VA BASE_EV OUT | d6 BASE_D6 OUT"""
import numpy as np, sys
sys.path.insert(0,'fe')
from evmass import cross_iso, iso_fit
from scipy.stats import rankdata, norm
prk=lambda x:norm.ppf((rankdata(x)-.5)/len(x))
z=np.load('data/train.npz'); pz=np.load('data/r8/pool_r6_rg.npz'); mode=sys.argv[1]
K4=['mnlx_lsf_k24_seed0','mnlx_tsf_k16_seed0','mnlx_tsf_k20_seed0','mnlx_warm_k12_seed0']
D6=['box3_mnlx_g6s01_d6_va','box4_mnlx_g6s23s4_d6_va','box5_mnlx_g6s01_k16_c6_va','box6_mnlx_g6k20s23_c6_va']
def S(p,ev):
    u,inv=np.unique(ev,return_inverse=True); return np.bincount(inv,weights=p)[inv]
if mode=='val':
    ev=z['r_ev'][pz['va_rowidx']]; y=pz['y_va'].astype(int); b=np.load(sys.argv[2]).astype(float)
    lm=np.mean([np.log(S(cross_iso(pz['va_'+k].astype(float),ev,y),ev)) for k in K4],0); c=lm-np.log(S(cross_iso(b,ev,y),ev))
elif mode=='eval':
    y=pz['y_va'].astype(int); ez=np.load('data/eval.npz'); rid=ez['r_rowid']; o=np.argsort(rid); pos=o[np.searchsorted(rid[o],pz['ev_rowid'])]; ev=ez['r_ev'][pos]
    bv=prk(np.load(sys.argv[2]).astype(float)); be=prk(np.load(sys.argv[3]).astype(float))
    lm=np.mean([np.log(S(iso_fit(prk(pz['va_'+k].astype(float)),y).predict(prk(pz['ev_'+k].astype(float))),ev)) for k in K4],0)
    c=lm-np.log(S(iso_fit(bv,y).predict(be),ev))
else:
    rows=np.load('data/r8/d6/box5_d6_rows.npy'); ev=z['r_ev'][rows]; y=np.load('data/r8/d6/box5_d6_y.npy').astype(int); b=np.load(sys.argv[2]).astype(float)
    lm=np.mean([np.log(S(cross_iso(np.load(f'data/r8/d6/{k}.npy').astype(float),ev,y),ev)) for k in D6],0); c=lm-np.log(S(cross_iso(b,ev,y),ev))
np.save(sys.argv[-1],c.astype(np.float32)); print('saved',sys.argv[-1],float(c.mean()),float(c.std()))
