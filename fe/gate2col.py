"""python fe/gate2col.py va|d6 BASE COL1 COL2 : rider gate with two columns, (w1,w2) by grid on training folds
(4 random event folds x seeds 7, 11), prints mean / per-fold delta AUC."""
import numpy as np, sys
sys.path.insert(0,'fe')
from qgate import fauc
from scipy.stats import rankdata, norm
z=np.load('data/train.npz'); pz=np.load('data/r8/pool_r6_rg.npz')
if sys.argv[1]=='va': y=pz['y_va'].astype(int); ev=z['r_ev'][pz['va_rowidx']]
else: y=np.load('data/r8/d6/box5_d6_y.npy').astype(int); ev=z['r_ev'][np.load('data/r8/d6/box5_d6_rows.npy')]
b=np.load(sys.argv[2]).astype(float); zz=lambda a:(a-a.mean())/a.std()
c1=zz(np.load(sys.argv[3]).astype(float)); c2=zz(np.load(sys.argv[4]).astype(float)); pb=norm.ppf((rankdata(b)-.5)/len(b))
u,inv=np.unique(ev,return_inverse=True); W=np.linspace(0,0.03,7); d=[];pk=[]
for seed in (7,11):
    f=np.random.default_rng(seed).integers(0,4,len(u))[inv]
    for k in range(4):
        tr,te=f!=k,f==k
        _,w1,w2=max((fauc(y[tr],pb[tr]+w1*c1[tr]+w2*c2[tr]),w1,w2) for w1 in W for w2 in W)
        pk.append((round(w1,3),round(w2,3))); d.append(fauc(y[te],pb[te]+w1*c1[te]+w2*c2[te])-fauc(y[te],pb[te]))
d=np.array(d); print(sys.argv[2],'2-col gate %+.6f pos %d/8 folds %s picks %s'%(d.mean(),(d>0).sum(),np.round(d*1e6,1).tolist(),pk),flush=True)
