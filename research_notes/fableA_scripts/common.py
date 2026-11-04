import numpy as np, time
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import svds
from scipy.stats import rankdata
D="dl/data/data/"; T=np.load(D+"train.npz"); M=np.load(D+"meta.npz")
NU,NI=int(M["n_users"]),int(M["n_items"]); C0=1737331200
r_ev,r_user,r_item,r_click=T["r_ev"],T["r_user"],T["r_item"],T["r_click"]
e_ts,e_user,e_tb,h_off,h_item,h_ts=T["e_ts"],T["e_user"],T["e_tb"],T["h_off"],T["h_item"],T["h_ts"]
rts=e_ts[r_ev]; hl=np.diff(h_off)
block_ev=r_ev.reshape(-1,10)[:,0]; blk_of_ev=np.empty(len(e_ts),np.int64); blk_of_ev[block_ev]=np.arange(len(block_ev))
hc=np.zeros(len(e_ts),np.int8); hc[block_ev]=r_click.reshape(-1,10).sum(1)  # has-click BY EVENT ID
def rows_of(evs): return (blk_of_ev[evs][:,None]*10+np.arange(10)).ravel()
ev_idx=np.repeat(np.arange(len(e_ts)),hl); key_h=np.unique(ev_idx.astype(np.int64)*NI+h_item.astype(np.int64))
def repeat_flag(rows): return np.isin(r_ev[rows].astype(np.int64)*NI+r_item[rows].astype(np.int64),key_h).astype(float)
def item_vectors(cut,K=8,center=True):
    m=(r_click==1)&(rts<cut); u1,i1,t1=r_user[m],r_item[m],rts[m]
    hu=e_user[ev_idx]; mh=h_ts<cut; u2,i2,t2=hu[mh],h_item[mh],h_ts[mh]
    u=np.r_[u1,u2]; i=np.r_[i1,i2]; t=np.r_[t1,t2]
    tm=(t//60-(h_ts.min()//60)).astype(np.int64); key=np.unique((u.astype(np.int64)*NI+i.astype(np.int64))*2**21+tm)
    ui=key//2**21; uu=(ui//NI).astype(int); ii=(ui%NI).astype(int)
    X=coo_matrix((np.ones(len(uu)),(uu,ii)),shape=(NU,NI)).tocsr(); X.sum_duplicates(); X.data=np.log1p(X.data)
    du=np.asarray(X.sum(1)).ravel()+1; di=np.asarray(X.sum(0)).ravel()+1
    W=csr_matrix(X.multiply(1/np.sqrt(du)[:,None]).multiply(1/np.sqrt(di)[None,:]))
    U,s,Vt=svds(W,k=K+1 if center else K)
    V=Vt.T*s
    if center: V=V-V.mean(0); V=V[:, :K] if False else V  # keep all comps after centering
    V/=np.linalg.norm(V,axis=1,keepdims=True)+1e-9
    return V
def user_vectors(evs,V):
    U=np.zeros((len(evs),V.shape[1]))
    for k,e in enumerate(evs):
        h=h_item[h_off[e]:h_off[e+1]]
        if len(h): v=V[h].sum(0); U[k]=v/(np.linalg.norm(v)+1e-9)
    return U
def within_demean(x,ev):
    evu,inv=np.unique(ev,return_inverse=True); m=np.bincount(inv,x)/np.bincount(inv); return x-m[inv]
def wauc(score10,Y10):
    cl=Y10.sum(1)==1; r=rankdata(score10[cl],axis=1); return (((r*Y10[cl]).sum(1)-1)/9).mean()
fold=lambda ev: (ev.astype(np.int64)*np.int64(2654435761)%2**32)%4
