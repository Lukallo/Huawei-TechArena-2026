"""Where does global AUC live? Decompose best validation predictions into event-level P(any) x within share,
and measure oracle ceilings for each part."""
import numpy as np
from sklearn.metrics import roc_auc_score as A
T = np.load("data/train.npz")
R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(float)
p = np.load("data/pt2tsf20_pva_lgb.npy").astype(float)
ev = T["r_ev"][R]; assert (np.diff(ev.reshape(-1,10),axis=1)==0).all()
n = len(y)//10; P = p.reshape(n,10); Y = y.reshape(n,10)
print("rows", len(y), "events", n, "global AUC", A(y,p))
S = P.sum(1); sh = P/S[:,None]; has = Y.max(1)
print("has-click rate", has.mean(), "event AUC of sum p", A(has, S), " mean sum p", S.mean())
w_in = np.mean([A(Y[i],P[i]) for i in np.where(has==1)[0][:20000]])
print("within-event AUC (clicked events)", w_in)
# oracle: perfect has-click (sum = has) times our share
for name, q in [("oracle P(any)=label x our share", (sh*np.where(has==1,0.99,0.01)[:,None])),
                ("our P(any) x oracle share", (S[:,None]*np.where(Y==1,0.9,0.1/9)*(has[:,None]) + S[:,None]*sh*(1-has[:,None]))),
                ("shuffle share within event (P(any) only)", np.repeat(S,10)),
                ("our share only, constant P(any)", sh)]:
    print(f"{name:45s} {A(y,q.ravel()):.5f}")
# P(any) improvement scenario: blend our log-odds of has with noise-free has
from scipy.special import logit, expit
lz = logit(np.clip(S,1e-6,1-1e-6))
for k in [0.1,0.2,0.3]:
    zz = lz + k*np.where(has==1,1,-1)
    q = expit(zz)[:,None]*sh
    print(f"P(any) logit nudged by +-{k}: event AUC {A(has,expit(zz)):.4f} global {A(y,q.ravel()):.5f}")
