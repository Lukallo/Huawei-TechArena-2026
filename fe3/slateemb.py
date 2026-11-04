"""Impression-profile features: does the recommender's candidate choice reveal user taste?
python fe3/slateemb.py VD K -> fe3/se_{name}_d{VD}.npy (pool va order when VD=4)"""
import sys, numpy as np, scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd
import time; T=time.time()
VD=int(sys.argv[1]); K=int(sys.argv[2]); T0=1737936000-7*86400; CUT=T0+VD*86400
t=dict(np.load('data/train.npz')); ets=t['e_ts']; ncut=np.searchsorted(ets,CUT)
nU,nI=54456,50000
pre=t['r_ev']<ncut; ru=t['r_user'][pre]; rit=t['r_item'][pre]
M=sp.csr_matrix((np.ones(pre.sum(),np.float32),(ru,rit)),shape=(nU,nI)); M.sum_duplicates(); M.data=np.log1p(M.data)
# tf-idf like column normalisation
idf=np.log(nU/(1+np.asarray((M>0).sum(0)).ravel())).astype(np.float32); M=M@sp.diags(idf)
rn=np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())+1e-6; M=sp.diags(1/rn)@M
U,s,Vt=randomized_svd(M,K,n_iter=4,random_state=0); print("svd",round(time.time()-T),flush=True); V=(Vt.T*np.sqrt(s)).astype(np.float32); V/=np.linalg.norm(V,axis=1,keepdims=True)+1e-6
Up=(M@V)  # user impression-profile vector
Up/=np.linalg.norm(Up,axis=1,keepdims=True)+1e-6
if VD==4: ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx']
else:
    aft=np.flatnonzero(ets>=CUT); _,fi=np.unique(t['e_user'][aft],return_index=True); va=np.sort(aft[fi])
    ri=np.flatnonzero(np.isin(t['r_ev'],va))
ev=t['r_ev'][ri]; it=t['r_item'][ri]; u=t['r_user'][ri]
_,inv=np.unique(ev,return_inverse=True); assert np.all(np.diff(inv)>=0)
Vi=V[it].reshape(-1,10,K); S=Vi.sum(1,keepdims=True); oth=(S-Vi)/9; oth/=np.linalg.norm(oth,axis=2,keepdims=True)+1e-6
f_slate=(Vi*oth).sum(2).ravel()
f_prof=(V[it]*Up[u]).sum(1)
# history click profile (event's own history)
hl=np.diff(t['h_off']); ue=np.unique(ev); H=np.zeros((len(ue),K),np.float32)
ho=t['h_off']; hl2=np.diff(ho)[ue]; hidx=np.concatenate([np.arange(ho[e],ho[e+1]) for e in ue]); grp=np.repeat(np.arange(len(ue)),hl2)
np.add.at(H,grp,V[t['h_item'][hidx]])
H/=np.linalg.norm(H,axis=1,keepdims=True)+1e-6; f_hist=(V[it]*H[inv]).sum(1)
# slate centroid vs user profile: centered candidate
f_rel=f_prof-(f_prof.reshape(-1,10).mean(1,keepdims=True)).repeat(10,1).ravel()
for k,v in dict(slate=f_slate,prof=f_prof,hist=f_hist,rel=f_rel).items(): np.save(f'fe3/se_{k}_k{K}_d{VD}.npy',v.astype(np.float32))
from sklearn.metrics import roc_auc_score
y=t['r_click'][ri]
print({k:round(roc_auc_score(y,v),4) for k,v in dict(slate=f_slate,prof=f_prof,hist=f_hist,rel=f_rel).items()})
