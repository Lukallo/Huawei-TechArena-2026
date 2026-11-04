"""fm-bomb-4: event-quality-dependent within-slate temperature over P5 (non-MNL choice noise test).
zc = centred(P5_within_dev * f(event)) for event-level f in {lse, max, spread}; Gate.one; halves by horizon. Label-free columns."""
import sys, numpy as np
sys.path.insert(0,'docs/LOOP_feinmaster/diag')
from fm_d3_common import Gate, cen
from fm_cohorts import val_cohorts
from sklearn.metrics import roc_auc_score as AUC
z=np.load('/home/reddy/fm_pool/pool_r6_rg.npz'); y=z['y_va'].astype(int); ri=z['va_rowidx']
p5=np.load('/home/reddy/fm_p5/box2_PROBE_P5_va.npy').astype(float)
T=np.load('data/train.npz'); coh,v=val_cohorts(T,ri); dh=v['dh']
S=p5.reshape(-1,10); dev=S-S.mean(1,keepdims=True)
lse=np.log(np.exp(S-S.max(1,keepdims=True)).sum(1))+S.max(1)
std=lambda a:(a-a.mean())/a.std()
f={'lse':std(lse),'max':std(S.max(1)),'mean':std(S.mean(1)),'spread':std(S.std(1)),'gap12':std(np.sort(S,1)[:,-1]-np.sort(S,1)[:,-2])}
G=Gate(y,p5,len(y)//10); early=dh<np.median(dh)
rng=np.random.default_rng(2)
G.one(cen(dev*rng.standard_normal((len(S),1))),'noise_x_dev')
for k,a in f.items():
    for nm,col in [('dev*'+k,dev*a[:,None]),('dev^2',dev**2) if k=='lse' else (None,None)]:
        if nm is None: continue
        d,gs,oof=G.one(cen(col),nm)
        print('      early %+.6f late %+.6f'%(AUC(y[early],oof[early])-AUC(y[early],p5[early]),AUC(y[~early],oof[~early])-AUC(y[~early],p5[~early])),flush=True)
