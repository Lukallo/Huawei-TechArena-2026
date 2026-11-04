import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.special import logsumexp
Z=np.load("dl/box_pool.npz"); evs=r_ev[Z["va_rowidx"]].reshape(-1,10)[:,0]
va=np.load("dl/box5_BL22_va.npy").astype(float); lv=logsumexp(va.reshape(-1,10),axis=1); m,sd=lv.mean(),lv.std()
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fe=~np.isin(ev6,evs); fr=np.repeat(fe,10); f6=np.repeat(fold(ev6),10)
s6=np.load("dl/box3_BL22_d6_base.npy").astype(float); z=np.repeat((logsumexp(s6.reshape(-1,10),axis=1)-m)/sd,10)
c=np.load("dl/srs5/data/fable5_carry_d6.npy").astype(float).ravel(); nz=c!=0; zc=(c-c[nz].mean())/c[nz].std()*nz
print("corr(LSE z, C2 z) on fresh d6 rows:", round(np.corrcoef(z[fr],zc[fr])[0,1],3))
b=AUC(y6[fr],s6[fr]); d=lambda x,mm=fr: (AUC(y6[mm],x[mm])-AUC(y6[mm],s6[mm]))*1e6
for lab,x in [("C2 -0.010",s6-0.01*zc),("C2 -0.015",s6-0.015*zc),("LSE -0.010",s6-0.01*z),("LSE -0.005",s6-0.005*z),("C2 -0.010 + LSE -0.010",s6-0.01*zc-0.01*z),("C2 -0.010 + LSE -0.005",s6-0.01*zc-0.005*z),("C2 -0.015 + LSE -0.010",s6-0.015*zc-0.01*z)]:
    print(f"{lab:26s} d6 fresh {d(x):+6.1f} halves {np.round([d(x,fr&(f6==k)) for k in range(4)],0)}")
