import numpy as np, time
from sklearn.cluster import MiniBatchKMeans, KMeans
SP='/tmp/claude-1640962601/-home-dcvetkovic-work-perftest-Huawei-TechArena-2026/de1f8bc8-3142-4fee-af89-958d5674c571/scratchpad/'
t0=time.time()
z=np.load('data/train.npz'); r_item=z['r_item']; h_off=z['h_off']; h_item=z['h_item']; h_ts=z['h_ts']
E=np.load(SP+'emb14.npz'); V=E['V']; n_i=E['n_i']; vev=E['vev']; s=E['s']
print('spectrum',np.round(s,3))
P=np.load('adx/pool_rg/pool_r6_rg.npz'); va=P['va_rowidx']; y=P['y_va'].reshape(-1,10)
items=r_item[va].reshape(-1,10)
clicked=y.sum(1)>0; pos=np.argmax(y,1)
hl=np.diff(h_off)[vev]
def hist_lists(ev):
    return [h_item[h_off[e]:h_off[e+1]] for e in ev]
H=hist_lists(vev)
def user_vec(Vn,w=None):
    U=np.zeros((len(H),Vn.shape[1]),np.float32)
    for k,h in enumerate(H):
        if len(h)==0: continue
        ww=np.ones(len(h)) if w is None else w[h]
        U[k]=(Vn[h]*ww[:,None]).sum(0)
    return U
def within(U,Vc):
    S=np.einsum('ek,eck->ec',U,Vc[items])
    S=S[clicked]; p=pos[clicked]
    sp_=S[np.arange(len(S)),p][:,None]
    return ((S<sp_).sum(1)/9).mean()
def unit(M): return M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-9)
Vn=unit(V); Vn1=unit(V[:,1:])  # drop popularity factor
U=user_vec(Vn); U1=unit(user_vec(Vn1))
print('baseline within: all14 %.4f  no-pop13 %.4f  raw(unnormalised items) %.4f'%(within(unit(U),Vn),within(U1,Vn1),within(unit(user_vec(V)),V)))
base=within(U1,Vn1)
# ---- T2 reliability weighting of history clicks
for kap in [1,3,10,30,100]:
    w=n_i/(n_i+kap); print('T2 kappa %4d within %.4f (%+.4f)'%(kap,within(unit(user_vec(Vn1,w)),Vn1),within(unit(user_vec(Vn1,w)),Vn1)-base))
# ---- T1 items: snap to k-means centroids
bins=[(0,8),(8,15),(15,30),(30,1e9)]
def within_bins(U,Vc):
    S=np.einsum('ek,eck->ec',U,Vc[items]); out=[]
    for lo,hi in bins:
        m=clicked&(n_i[items[np.arange(len(items)),pos]]>=lo)&(n_i[items[np.arange(len(items)),pos]]<hi)
        Sm=S[m]; p=pos[m]; sp_=Sm[np.arange(len(Sm)),p][:,None]; out.append(((Sm<sp_).sum(1)/9).mean())
    return out
print('T1 items base by clicked-item count bin', np.round(within_bins(U1,Vn1),4))
rng=np.random.default_rng(0)
for Kc in [64,256,1024,4096]:
    km=MiniBatchKMeans(Kc,random_state=0,batch_size=4096,n_init=3).fit(Vn1)
    C=unit(km.cluster_centers_[km.labels_])
    for lam in [0.5,1.0,99]:
        Vs=unit(Vn1+lam*C) if lam<99 else C
        print('T1 items K=%4d lam=%s within %.4f (%+.4f) bins %s'%(Kc,lam,within(U1,Vs),within(U1,Vs)-base,np.round(within_bins(U1,Vs),4)))
    print('   ', time.time()-t0)
# ---- T1 users: prototypes fitted on heavy users' pre-C4 means, snap val users
M=np.load(SP+'umean.npz'); Um=M['Umean'][:,1:]; cnt=M['cnt']
heavy=cnt>=15; Uh=unit(Um[heavy]); print('heavy users',heavy.sum())
hbins=[(1,5),(5,10),(10,20),(20,21)]
def within_hbins(U,Vc):
    S=np.einsum('ek,eck->ec',U,Vc[items]); out=[]
    for lo,hi in hbins:
        m=clicked&(hl>=lo)&(hl<hi); Sm=S[m]; p=pos[m]; sp_=Sm[np.arange(len(Sm)),p][:,None]; out.append(((Sm<sp_).sum(1)/9).mean())
    return out
print('T1 users base by h_len bin', np.round(within_hbins(U1,Vn1),4))
for Kc in [64,256,1024,4096]:
    km=MiniBatchKMeans(Kc,random_state=0,batch_size=4096,n_init=3).fit(Uh)
    lab=km.predict(U1); C=unit(km.cluster_centers_[lab])
    for lam in [0.5,1.0,99]:
        Us=unit(U1+lam*C) if lam<99 else C
        print('T1 users K=%4d lam=%s within %.4f (%+.4f) hbins %s'%(Kc,lam,within(Us,Vn1),within(Us,Vn1)-base,np.round(within_hbins(Us,Vn1),4)))
# ---- T3 diagonal metric, cross-fit on val halves
from scipy.optimize import minimize
S_full=np.einsum('ek,eck->eck',U1,Vn1[items])  # per-dim products
Sc=S_full[clicked]; pc=pos[clicked]
half=rng.random(len(Sc))<0.5
def nll(w,idx):
    L=(Sc[idx]*w).sum(2)*6.0; L=L-L.max(1,keepdims=True)
    return -(L[np.arange(idx.sum()),pc[idx]]-np.log(np.exp(L).sum(1))).mean()
res=[]
for tr,te in [(half,~half),(~half,half)]:
    w=minimize(nll,np.ones(13),args=(tr,),method='L-BFGS-B').x
    L=(Sc[te]*w).sum(2); sp_=L[np.arange(te.sum()),pc[te]][:,None]; a=((L<sp_).sum(1)/9).mean()
    L0=Sc[te].sum(2); sp0=L0[np.arange(te.sum()),pc[te]][:,None]; a0=((L0<sp0).sum(1)/9).mean()
    res.append((a0,a)); print('T3 weights',np.round(w/w.mean(),2))
print('T3 diag metric cross-fit: base %.4f -> %.4f'%(np.mean([r[0] for r in res]),np.mean([r[1] for r in res])))
print('done',time.time()-t0)
