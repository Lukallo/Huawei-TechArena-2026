"""Strict H33 gate: the isotonic maps (base and the four MNL families) are fit on the training folds only, inside each
of the 8 folds, then the cap and MNL-mass columns are built for all rows, (w1, w2) chosen on the training folds.
python fe/gate_strict.py va BASE | d6 BASE"""
import numpy as np, sys
sys.path.insert(0,'fe')
from qgate import fauc
from evmass import iso_fit
from scipy.stats import rankdata, norm
z=np.load('data/train.npz'); pz=np.load('data/r8/pool_r6_rg.npz')
if sys.argv[1]=='va':
    y=pz['y_va'].astype(int); ev=z['r_ev'][pz['va_rowidx']]; M=[pz['va_'+k].astype(float) for k in ['mnlx_lsf_k24_seed0','mnlx_tsf_k16_seed0','mnlx_tsf_k20_seed0','mnlx_warm_k12_seed0']]
else:
    y=np.load('data/r8/d6/box5_d6_y.npy').astype(int); ev=z['r_ev'][np.load('data/r8/d6/box5_d6_rows.npy')]
    M=[np.load(f'data/r8/d6/{k}.npy').astype(float) for k in ['box3_mnlx_g6s01_d6_va','box4_mnlx_g6s23s4_d6_va','box5_mnlx_g6s01_k16_c6_va','box6_mnlx_g6k20s23_c6_va']]
b=np.load(sys.argv[2]).astype(float); u,inv=np.unique(ev,return_inverse=True); pb=norm.ppf((rankdata(b)-.5)/len(b))
zz=lambda a:(a-a.mean())/a.std(); S=lambda p:np.bincount(inv,weights=p)[inv]
W1=np.linspace(0,0.03,7); W2=np.linspace(0,0.03,7); d1=[]; d2=[]
for seed in (7,11):
    f=np.random.default_rng(seed).integers(0,4,len(u))[inv]
    for k in range(4):
        tr,te=f!=k,f==k
        Sb=S(iso_fit(b[tr],y[tr]).predict(b)); c1=zz(-np.maximum(Sb-0.7,0))
        c2=zz(np.mean([np.log(S(iso_fit(m[tr],y[tr]).predict(m))) for m in M],0)-np.log(Sb))
        _,w=max((fauc(y[tr],pb[tr]+w*c1[tr]),w) for w in W1); d1.append(fauc(y[te],pb[te]+w*c1[te])-fauc(y[te],pb[te]))
        _,w1,w2=max((fauc(y[tr],pb[tr]+w1*c1[tr]+w2*c2[tr]),w1,w2) for w1 in W1 for w2 in W2)
        d2.append(fauc(y[te],pb[te]+w1*c1[te]+w2*c2[te])-fauc(y[te],pb[te]))
d1=np.array(d1); d2=np.array(d2)
print(sys.argv[2],'STRICT cap only %+.6f pos %d/8 | cap+mnl4 %+.6f pos %d/8 folds %s'%(d1.mean(),(d1>0).sum(),d2.mean(),(d2>0).sum(),np.round(d2*1e6,1).tolist()),flush=True)
