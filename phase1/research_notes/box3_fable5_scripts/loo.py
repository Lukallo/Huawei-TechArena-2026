import numpy as np, time
SP='/tmp/claude-1640962601/-home-dcvetkovic-work-perftest-Huawei-TechArena-2026/de1f8bc8-3142-4fee-af89-958d5674c571/scratchpad/'
t0=time.time()
z=np.load('data/train.npz'); r_ev=z['r_ev']; r_user=z['r_user']; r_item=z['r_item']; r_click=z['r_click']
e_user=z['e_user']; e_ts=z['e_ts']; h_off=z['h_off']; h_item=z['h_item']; h_ts=z['h_ts']
nU=int(np.load('data/meta.npz')['n_users']); nI=int(np.load('data/meta.npz')['n_items'])
C4=1737331200+4*86400
lm=(r_click==1)&(e_ts[r_ev]<C4); lu=r_user[lm]; li=r_item[lm]; lt=e_ts[r_ev[lm]]
ev_of_h=np.repeat(np.arange(len(e_user)), np.diff(h_off)); hm=h_ts<C4
U_=np.concatenate([lu,e_user[ev_of_h[hm]]]); I_=np.concatenate([li,h_item[hm]]); T_=np.concatenate([lt,h_ts[hm]])
pair=U_.astype(np.int64)*nI+I_.astype(np.int64); key=np.unique((pair<<21)|((T_-1700000000)//60).astype(np.int64))
pair=key>>21; cu=pair//nI; ci=pair%nI
E=np.load(SP+'emb14.npz'); V=E['V'][:,1:]; vev=E['vev']; n_i=E['n_i']
P=np.load('adx/pool_rg/pool_r6_rg.npz'); va=P['va_rowidx']; y=P['y_va'].reshape(-1,10)
items=r_item[va].reshape(-1,10); clicked=y.sum(1)>0; pos=np.argmax(y,1)
H=[h_item[h_off[e]:h_off[e+1]] for e in vev]
def unit(M): return M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-9)
def val_users(Vn):
    U=np.zeros((len(H),Vn.shape[1]),np.float32)
    for k,h in enumerate(H):
        if len(h): U[k]=Vn[h].sum(0)
    return unit(U)
def within(U,Vc):
    S=np.einsum('ek,eck->ec',U,Vc[items])[clicked]; p=pos[clicked]
    sp_=S[np.arange(len(S)),p][:,None]; return ((S<sp_).sum(1)/9).mean()
def within_bins(U,Vc,bins=[(0,8),(8,15),(15,30),(30,1e9)]):
    S=np.einsum('ek,eck->ec',U,Vc[items]); out=[]
    cnt=n_i[items[np.arange(len(items)),pos]]
    for lo,hi in bins:
        m=clicked&(cnt>=lo)&(cnt<hi); Sm=S[m]; p=pos[m]; sp_=Sm[np.arange(len(Sm)),p][:,None]; out.append(round(((Sm<sp_).sum(1)/9).mean(),4))
    return out
Vn=unit(V); m_u=np.bincount(cu,minlength=nU).astype(float)
print('base within %.4f'%within(val_users(Vn),Vn), within_bins(val_users(Vn),Vn))
def user_sums(Vn):
    S=np.zeros((nU,Vn.shape[1]),np.float32); np.add.at(S,cu,Vn[ci]); return S
def refit_items(Vn, loo, alpha=0.0, kap=None):
    S=user_sums(Vn)
    if loo:
        Uc=unit(S[cu]-Vn[ci])            # user vector without this click
    else:
        Uc=unit(S[cu])
    w=np.ones(len(cu)) if kap is None else (m_u[cu]/(m_u[cu]+kap))
    V2=np.zeros_like(Vn); np.add.at(V2,ci,Uc*w[:,None]); V2+=alpha*Vn
    return unit(V2)
for alpha in [0.0,2.0,5.0]:
    for loo in [False,True]:
        V2=refit_items(Vn,loo,alpha); u2=val_users(V2)
        print('alpha %.0f loo=%d  within %.4f  bins %s'%(alpha,loo,within(u2,V2),within_bins(u2,V2)))
# two rounds
V2=refit_items(Vn,False,2.0); V3=refit_items(V2,False,2.0); print('2 rounds std within %.4f'%within(val_users(V3),V3))
V2=refit_items(Vn,True,2.0); V3=refit_items(V2,True,2.0); print('2 rounds loo within %.4f'%within(val_users(V3),V3))
# Hyp C: user-reliability weights in item refit
for kap in [3,10,30]:
    V2=refit_items(Vn,True,2.0,kap); print('loo + user weight kappa %d within %.4f'%(kap,within(val_users(V2),V2)))
print(time.time()-t0)
