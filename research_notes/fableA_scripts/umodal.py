import sys; sys.path.insert(0,"work"); from common import *
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
C4=C0+4*86400; V=item_vectors(C4); d=V.shape[1]
# warm users: one Rocchio per user from the latest event with h_len==20 before C4
evs=np.where((e_ts<C4)&(hl==20))[0]; u=e_user[evs]; _,last=np.unique(u[::-1],return_index=True); evs=evs[::-1][last]
rng=np.random.default_rng(0); rng.shuffle(evs); evs=evs[:20000]
U=np.array([ (lambda v: v/(np.linalg.norm(v)+1e-9))(V[h_item[h_off[e]:h_off[e+1]]].sum(0)) for e in evs])
R=np.linalg.norm(U.mean(0)); ev_cov=np.linalg.eigvalsh(np.cov(U.T))[::-1]
print(f"warm users {len(U)}, dim {d}, resultant length |mean u| {R:.3f}, covariance eigenvalues (anisotropy) {np.round(ev_cov/ev_cov.sum(),3)}")
# isotropic null matched on resultant length: random unit vectors + R*mean direction, renormalised
m=U.mean(0)/R; Z=rng.standard_normal(U.shape); Z/=np.linalg.norm(Z,axis=1,keepdims=True); Zn=Z+ (R/(1-R+1e-9))*0.0; 
# simple null: vMF-like via adding bias then renormalising; tune bias so |mean| matches
lo,hi=0,5
for _ in range(25):
    b=(lo+hi)/2; Zn=Z+b*m; Zn/=np.linalg.norm(Zn,axis=1,keepdims=True); 
    if np.linalg.norm(Zn.mean(0))<R: lo=b
    else: hi=b
print(f"null |mean| {np.linalg.norm(Zn.mean(0)):.3f}")
idx=rng.choice(len(U),5000,replace=False)
for K in (10,20,40):
    km=KMeans(K,n_init=3,random_state=0).fit(U); kn=KMeans(K,n_init=3,random_state=0).fit(Zn)
    s=silhouette_score(U[idx],km.labels_[idx]); sn=silhouette_score(Zn[idx],kn.labels_[idx])
    print(f"K={K}: silhouette real {s:.4f} vs isotropic null {sn:.4f} | inertia real {km.inertia_/len(U):.4f} null {kn.inertia_/len(U):.4f}")
