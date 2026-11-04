import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); ev=r_ev[rows]
p5=np.load("dl/box2_PROBE_P5_va.npy"); j6=np.load("dl/box1_j6n16_va.npy").ravel(); w6=np.load("dl/wolf_w6b_va.npy").astype(float).ravel()
base=AUC(y,p5); print("P5",round(base,6))
rng=np.random.default_rng(0)
def shuf_within(z):
    z10=z.reshape(-1,10).copy(); idx=np.argsort(rng.random(z10.shape),axis=1); return np.take_along_axis(z10,idx,1).ravel()
def shuf_events(z):
    z10=z.reshape(-1,10); return z10[rng.permutation(len(z10))].ravel()
for g in [0.025,0.05,0.1]:
    r=[]; 
    for rep in range(5): r.append((AUC(y,p5+g*shuf_within(j6))-base)*1e5)
    e=[]; 
    for rep in range(5): e.append((AUC(y,p5+g*shuf_events(j6))-base)*1e5)
    n=(AUC(y,p5+g*rng.standard_normal(len(p5)))-base)*1e5
    print(f"g {g}: within-shuffled J6 Δ {np.mean(r):+.2f}e-5 (sd {np.std(r):.2f}) | event-shuffled J6 Δ {np.mean(e):+.2f}e-5 | gaussian noise Δ {n:+.2f}e-5 | real J6 Δ {((AUC(y,p5+g*j6)-base)*1e5):+.2f}e-5 | real W6b Δ {((AUC(y,p5+g*(w6-w6.mean())/w6.std())-base)*1e5):+.2f}e-5 (W6b is already IN P5 at 0.034)")
