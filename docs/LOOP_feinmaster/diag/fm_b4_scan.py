"""fm-bomb-4: Gate.one scan of label-free repeat/exposure/activity features over P5 (centred and uncentred),
noise controls, horizon halves. Then an LGB residual (init = logistic(P5)), user folds = Gate folds."""
import sys, numpy as np
sys.path.insert(0,'docs/LOOP_feinmaster/diag')
from fm_d3_common import Gate, cen
from sklearn.metrics import roc_auc_score as AUC
z=np.load('/home/reddy/fm_pool/pool_r6_rg.npz'); y=z['y_va'].astype(int)
p5=np.load('/home/reddy/fm_p5/box2_PROBE_P5_va.npy').astype(float)
F={k:v.astype(float) for k,v in np.load('data/fm_b4_feat_va.npz').items()}
dh=F['dh']; early=dh<np.median(dh)
std=lambda a:(a-a.mean())/(a.std()+1e-12)
G=Gate(y,p5,len(y)//10)
rep=(F['nclk']>0).astype(float)
cols={'rep':rep,'log1p_nclk':np.log1p(F['nclk']),'rep_x_logage':rep*np.log1p(np.maximum(F['age_c'],0)),
 'rep_x_showsince':rep*np.log1p(F['show_since']),'skipshow':(F['nshow']>0)*(1-rep),'log1p_nshow':np.log1p(F['nshow']),
 'log_icnt':np.log1p(F['icnt']),'ictr':(F['iclk']+1)/(F['icnt']+16),'uctr':(F['uclk']+1)/(F['uimp']+16),'log_gap':np.log1p(np.maximum(F['gap'],0)),
 'log_lastclk_age':np.log1p(np.maximum(F['lastclk_age'],0)),'tb':F['tb'],'dt':F['dt']}
rng=np.random.default_rng(3)
G.one(cen(rng.standard_normal(len(y))),'noise_cen'); G.one(std(np.repeat(rng.standard_normal(len(y)//10),10)),'noise_unc')
res={}
for k,c in cols.items():
    for mode,zc in [('cen',cen(c)),('unc',std(c))]:
        if np.all(zc==0) or not np.isfinite(zc).all(): continue
        d,gs,oof=G.one(zc,f'{k}:{mode}')
        res[f'{k}:{mode}']=d.mean()
        print('      early %+.6f late %+.6f'%(AUC(y[early],oof[early])-AUC(y[early],p5[early]),AUC(y[~early],oof[~early])-AUC(y[~early],p5[~early])),flush=True)
print('top',sorted(res.items(),key=lambda x:-x[1])[:5])
