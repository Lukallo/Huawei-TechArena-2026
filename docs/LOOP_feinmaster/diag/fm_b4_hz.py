"""fm-bomb-4: uncentred event-level offsets over P5 (horizon, activity) via Gate.one; time halves by horizon.
Label-free columns: event time - C4, user pre-C4 impressions, history length."""
import sys, numpy as np
sys.path.insert(0,'docs/LOOP_feinmaster/diag')
from fm_d3_common import Gate
from fm_cohorts import val_cohorts
from sklearn.metrics import roc_auc_score as AUC
z=np.load('/home/reddy/fm_pool/pool_r6_rg.npz'); y=z['y_va'].astype(int); ri=z['va_rowidx']
p5=np.load('/home/reddy/fm_p5/box2_PROBE_P5_va.npy').astype(float)
T=np.load('data/train.npz')
coh,v=val_cohorts(T,ri)
dh,uimp,hl=v['dh'],v['uimp'].astype(float),v['hl'].astype(float)
std=lambda a:(a-a.mean())/a.std()
G=Gate(y,p5,len(y)//10)
rng=np.random.default_rng(1)
cols={'noise_evt':np.repeat(rng.standard_normal(len(y)//10),10),'dh':dh,'log1p_dh':np.log1p(dh),'sqrt_dh':np.sqrt(dh),
 'log1p_uimp':np.log1p(uimp),'log1p_hl':np.log1p(hl),'dh_x_lowimp':dh*(uimp<30)}
early=dh<np.median(dh)
for k,c in cols.items():
    zc=std(np.asarray(c,float)); d,gs,oof=G.one(zc,k)
    # time halves: AUC delta on early/late half of horizon (oof vs base) and early/late by event time-of-day halves
    for nm,m in [('early',early),('late',~early)]:
        print(f'      {nm}: {AUC(y[m],oof[m])-AUC(y[m],p5[m]):+.6f}',end='')
    print()
