import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
C4=C0+4*86400; V=item_vectors(C4)
# warm events >= C4 with h_len == 20: p = unit Rocchio of the LAST k clicks, t = unit Rocchio of all 20
evs=np.where((e_ts>=C4)&(hl==20)&(hc==1))[0]; rng=np.random.default_rng(0); rng.shuffle(evs); evs=evs[:60000]
def roc(e,k):
    h=h_item[h_off[e]:h_off[e+1]][-k:] if k else h_item[h_off[e]:h_off[e+1]]; v=V[h].sum(0); return v/(np.linalg.norm(v)+1e-9)
T=np.array([roc(e,0) for e in evs]); n=len(evs); tr=slice(0,n//2); te=slice(n//2,n)
rows=rows_of(evs); Vs=V[r_item[rows]].reshape(-1,10,V.shape[1]); Y=r_click[rows].reshape(-1,10).astype(float)
for k in (1,2,3):
    P=np.array([roc(e,k) for e in evs]); d=P.shape[1]
    lam=1.0; G=np.linalg.solve(P[tr].T@P[tr]+lam*np.eye(d),P[tr].T@T[tr])   # ridge P -> T
    ev_,_=np.linalg.eig(G); sym=np.linalg.norm(G-G.T)/np.linalg.norm(G); offd=np.linalg.norm(G-np.diag(np.diag(G)))/np.linalg.norm(G); s=np.trace(G)/d
    # does G(p) rank better than p on the test events? within-AUC of dot with slate items
    def wa(U): return wauc(np.einsum('ek,eik->ei',U,Vs[te]),Y[te])
    Gp=P[te]@G; Gp/=np.linalg.norm(Gp,axis=1,keepdims=True)+1e-9
    print(f"k={k}: G trace/d {s:.3f}, |G−Gᵀ|/|G| {sym:.3f}, off-diag share {offd:.3f}, eigen range [{ev_.real.min():.3f},{ev_.real.max():.3f}] | cos(G p, t) {np.mean((Gp*T[te]).sum(1)):.4f} vs cos(p, t) {np.mean((P[te]*T[te]).sum(1)):.4f} | within-AUC: p {wa(P[te]):.4f}, G(p) {wa(Gp):.4f}, full t {wa(T[te]):.4f}")
