import numpy as np, sys
from sklearn.metrics import roc_auc_score as A
d = sys.argv[1]
T = np.load(f"{d}/train.npz"); tr = np.load(f"{d}/truth.npz")
R = np.load(f"{d}/ovn_Rva.npy"); y = np.load(f"{d}/ovn_yva.npy").astype(float); p = np.load(f"{d}/ovn_pva_lgb.npy")
pt = tr["p_train"][R].astype(float); n=len(y)//10
def dec(q, nm):
    Q=q.reshape(n,10); S=Q.sum(1); has=y.reshape(n,10).max(1)
    print(f"{nm:10s} global {A(y,q):.4f} event {A(has,S):.4f} share-only {A(y,(Q/S[:,None]).ravel()):.4f}")
print(d, tr["params"]); dec(p,"pipeline"); dec(pt,"truth")
# truth for has with our share, and our has with true share
Q=p.reshape(n,10); Qt=pt.reshape(n,10)
mix = (Qt.sum(1)[:,None]*Q/Q.sum(1)[:,None]).ravel(); print("true P(any) x our share", A(y,mix))
mix2 = (Q.sum(1)[:,None]*Qt/Qt.sum(1)[:,None]).ravel(); print("our P(any) x true share", A(y,mix2))
