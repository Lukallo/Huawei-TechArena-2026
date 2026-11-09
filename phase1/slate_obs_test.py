"""Perplexity R2 falsification: is the slate a user-conditioned observation of taste?
Test: can the user's history-taste rank TRUE slate members above random distractors? If AUC>0.5 (vs ~0.5 null),
slates carry info about u -> slate-as-observation worth pursuing. Also fit alpha and the elliptical-metric probe."""
import sys, numpy as np
from sklearn.metrics import roc_auc_score
sys.argv = sys.argv[:1]
import sph_user_exp as SU
X, P, Vs = SU.X, SU.P, SU.Vs; c = X.c
import taste_exp as TE; T = TE.T; rts = T["e_ts"][T["r_ev"]]
# user taste direction from CLICKS only (history), before c — this must NOT use slate membership
lu, li = X.lu, X.li
Qa = np.zeros((P.NU,8),np.float32); np.add.at(Qa,lu,Vs[li]); Qa/=np.maximum(np.bincount(lu,minlength=P.NU)[:,None],1)
Ud = Qa/(np.linalg.norm(Qa,axis=1,keepdims=True)+1e-9)
o=np.argsort(T["r_ev"],kind="stable"); C=T["r_item"][o].reshape(-1,10)
evmask=T["e_ts"]<c; evs=np.where(evmask)[0]; eu=T["e_user"][evs]; Ce=C[evs]
has_taste = np.linalg.norm(Qa[eu],axis=1)>1e-6
evs,eu,Ce = evs[has_taste],eu[has_taste],Ce[has_taste]
rng=np.random.default_rng(0)
# subsample events for speed
idx=rng.choice(len(evs),min(60000,len(evs)),replace=False); eu,Ce=eu[idx],Ce[idx]
U=Ud[eu]                                              # event user taste directions
# TEST 1: slate-member vs random-distractor discrimination
slate_sc=np.einsum("ed,ekd->ek",U,Vs[Ce]).ravel()    # 10 per event, true members
dist=rng.integers(0,P.NI,Ce.shape); dist_sc=np.einsum("ed,ekd->ek",U,Vs[dist]).ravel()
yy=np.r_[np.ones(len(slate_sc)),np.zeros(len(dist_sc))]; ss=np.r_[slate_sc,dist_sc]
auc=roc_auc_score(yy,ss)
print(f"SLATE-MEMBERSHIP AUC (user taste ranks true slate items vs random distractors): {auc:.4f}")
print(f"  (0.50 = slates NOT user-conditioned; >0.52 = slate carries taste info worth using)")
# TEST 2: slate-centroid alignment vs cross-user null
me=Vs[Ce].sum(1); muS=me/(np.linalg.norm(me,axis=1,keepdims=True)+1e-9)
align=np.einsum("ed,ed->e",U,muS)
perm=rng.permutation(len(U)); null=np.einsum("ed,ed->e",U[perm],muS)
print(f"slate-centroid alignment cos(mu_S, u_hat): real {align.mean():.4f}  null(cross-user) {null.mean():.4f}")
# fit global alpha: logistic of membership on u.v (member vs distractor), crude
from sklearn.linear_model import LogisticRegression
Xa=ss.reshape(-1,1); lr=LogisticRegression().fit(Xa,yy); print(f"  fitted alpha (membership slope on u.v): {lr.coef_[0,0]:.3f}")
# ELLIPTICAL METRIC probe: fit diagonal Omega on within-event clicked-vs-nonclicked, shrink to I
Yb=T["r_click"][o].reshape(-1,10)[evmask][has_taste][idx]
clk=Yb.argmax(1); hasc=Yb.max(1)==1
Uc=U[hasc]; Cc=Ce[hasc]; ch=clk[hasc]
# features: per candidate, elementwise u_d * v_jd (8 dims); label = clicked within event -> within-event logistic
Vcc=Vs[Cc]; feat=(Uc[:,None,:]*Vcc)                  # nev x 10 x 8
Ylab=np.zeros((len(Uc),10)); Ylab[np.arange(len(Uc)),ch]=1
Fm=feat.reshape(-1,8); Ym=Ylab.ravel()
lr2=LogisticRegression(C=0.1,max_iter=200).fit(Fm,Ym); om=lr2.coef_[0]
print(f"elliptical Omega (should be ~equal if isotropic): {np.round(om/om.mean(),2)}")
base=np.einsum("ekd,ekd->ek",Uc[:,None,:]*np.ones((1,10,1)),Vcc) if False else np.einsum("ed,ekd->ek",Uc,Vcc)
ell=np.einsum("ed,ekd->ek",Uc*om,Vcc)
def within(S): r=S.argsort(1).argsort(1); return r[np.arange(len(S)),ch].mean()/9
print(f"within-event AUC: isotropic u.v {within(base):.4f}  vs elliptical u.Omega.v {within(ell):.4f}")
