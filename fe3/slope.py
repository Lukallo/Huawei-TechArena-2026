import numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
t=np.load('data/train.npz'); z=np.load('data/r8/pool_r6_rg.npz'); ri=z['va_rowidx']; y=z['y_va']
b=np.load('data/r8/box2_PROBE_P5_va.npy').astype(float); pb=norm.ppf((rankdata(b)-.5)/len(b))
ev=t['r_ev'][ri]; CUT=1737936000-3*86400; tc=(t['e_ts'][ev]-CUT)/3600
E=np.load('fe3/evfeat.npz'); X=E['X']; nm=list(E['names'])
def sl(name,v,bins):
    d=np.digitize(v,bins)
    for k in np.unique(d):
        m=d==k; lr=LogisticRegression(C=1e4).fit(pb[m,None],y[m]); print(name,k,m.sum(),'slope',lr.coef_[0,0].round(3),'icpt',lr.intercept_[0].round(3))
sl('tcut',tc,[6,24,48])
sl('hlen',X[ev,nm.index('hlen')],[5,10,20])
sl('nprior',X[ev,nm.index('nprior')],[3,8,15])
sl('pctr',X[ev,nm.index('pctr')],[0.5,0.65,0.8])
