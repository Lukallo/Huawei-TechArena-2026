"""Fable R2: (Q1a) leave-one-out taste for repeat candidates + gamma reconciliation; (G1) slate non-repeat gating."""
import sys, numpy as np
from scipy.optimize import minimize_scalar
sys.argv=sys.argv[:1]
import sph_user_exp as SU
X,P,Vs=SU.X,SU.P,SU.Vs; c=X.c; lu,li=X.lu,X.li; it=SU.it; ue=SU.ue
Qsum=np.zeros((P.NU,8),np.float32); np.add.at(Qsum,lu,Vs[li]); n=np.bincount(lu,minlength=P.NU).astype(np.float32)
# per-(user,item) click counts
uik=lu.astype(np.int64)*P.NI+li; kk,kc=np.unique(uik,return_counts=True)
rowu=ue[X.ev_local].astype(np.int64)
q=rowu*P.NI+it; pos=np.clip(np.searchsorted(kk,q),0,len(kk)-1); cnt_uj=np.where(kk[pos]==q,kc[pos],0).astype(np.float32)
# full vs LOO taste score
uf=Qsum[rowu]; tf=np.einsum("rd,rd->r",uf/np.maximum(n[rowu,None],1),Vs[it])
uloo=(Qsum[rowu]-cnt_uj[:,None]*Vs[it])/np.maximum(n[rowu]-cnt_uj,1)[:,None]
tl=np.einsum("rd,rd->r",uloo,Vs[it])
rep=cnt_uj>0
print(f"repeat rows: {rep.mean()*100:.2f}%  | mean full taste on repeats {tf[rep].mean():.3f}  LOO taste on repeats {tl[rep].mean():.3f}  (inflation {tf[rep].mean()-tl[rep].mean():+.3f})")
Y=X.Y; has=X.has
def within(s):
    S=s.reshape(-1,10)[has]; Yc=Y[has]; sc=S[Yc==1][:,None]
    return float(((S<sc).sum(1)+0.5*((S==sc).sum(1)-1)).mean()/9)
print(f"within-event AUC: full-taste {within(tf):.4f}  LOO-taste {within(tl):.4f}")
# gamma reconciliation: fit choice model gamma with full vs LOO taste (beta fixed ~ scale)
Cv=it.reshape(-1,10); REP=rep.reshape(-1,10); chosen=Y.argmax(1)
def nll(g,tmat):
    T=tmat.reshape(-1,10)*8.0 + g*REP[:,:]   # beta~8 scale
    T=T[has]; mx=T.max(1,keepdims=True); return float((mx[:,0]+np.log(np.exp(T-mx).sum(1))-(T[np.arange(len(T)),chosen[has]])).mean())
gf=minimize_scalar(lambda g:nll(g,tf),bounds=(-1,3),method="bounded").x
gl=minimize_scalar(lambda g:nll(g,tl),bounds=(-1,3),method="bounded").x
print(f"fitted gamma (repeat bonus): full-taste {gf:.3f}  LOO-taste {gl:.3f}   (Fable predicts LOO raises gamma toward 0.5-1.0)")
# G1 slate gating: mean history-taste . v over NON-REPEAT candidates vs user-permuted null
Ud=Qsum/np.maximum(n[:,None],1); Ud/=np.linalg.norm(Ud,axis=1,keepdims=True)+1e-9
nonrep=~rep
sc_nr=np.einsum("rd,rd->r",Ud[rowu][nonrep],Vs[it[nonrep]])
rng=np.random.default_rng(0); perm=rng.permutation(len(rowu))
null_nr=np.einsum("rd,rd->r",Ud[rowu[perm]][nonrep],Vs[it[nonrep]])
print(f"G1 slate gate: mean history-taste . v on NON-REPEAT candidates {sc_nr.mean():.4f}  vs user-permuted null {null_nr.mean():.4f}")
print(f"  (Fable: ~0 => weak slate corr is entirely injected repeats, lever dead; >0.05 => slate channel alive)")
