import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
t=np.load('data/train.npz'); z=np.load('data/r8/pool_r6_rg.npz'); ri=z['va_rowidx']; y=z['y_va'].astype(float)
b=np.load('data/r8/box2_PROBE_P5_va.npy').astype(float); p=IsotonicRegression(out_of_bounds='clip').fit(b,y).predict(b)
ev=t['r_ev'][ri]; it=t['r_item'][ri]; T0=1737936000-7*86400; CUT=T0+4*86400
pre=t['r_ev']<np.searchsorted(t['e_ts'],CUT)  # rows of events before cutoff
icnt=np.bincount(t['r_item'][pre],minlength=t['r_item'].max()+1); iclk=np.bincount(t['r_item'][pre],t['r_click'][pre],minlength=len(icnt))
# item first-seen time
fs=np.full(len(icnt),np.inf); np.minimum.at(fs,t['r_item'],t['e_ts'][t['r_ev']].astype(float))
F=np.load('fe3/evfeat.npz'); X=F['X']; nm=list(F['names'])
def rep(name,v,bins):
    d=np.digitize(v,bins)
    for k in np.unique(d):
        m=d==k; 
        if m.sum()<2000: continue
        print(f'{name}[{k}] n={m.sum():7d} y={y[m].mean():.4f} p={p[m].mean():.4f} res={y[m].mean()-p[m].mean():+.4f} auc={roc_auc_score(y[m],b[m]) if 0<y[m].sum()<m.sum() else 0:.4f}')
rep('icnt',icnt[it],[1,10,100,1000,10000])
rep('iage_d',(t['e_ts'][ev]-fs[it])/86400,[0.01,0.5,1,2,4,6])
rep('hlen',X[ev,nm.index('hlen')],[1,5,10,20])
rep('tcut_h',(t['e_ts'][ev]-CUT)/3600,[1,6,24,48])
rep('nprior',X[ev,nm.index('nprior')],[1,3,6,12])
rep('hour',X[ev,nm.index('hour')],[3,6,9,12,15,18,21])
rep('dow',X[ev,nm.index('dow')],[1,2,3,4,5,6])
