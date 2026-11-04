import numpy as np, multiprocessing as mp, json
from sklearn.metrics import roc_auc_score as AUC
X4 = np.load('box3_r170_X_c4.npy').astype(np.float64); y4 = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['y_va'].astype(int); E4 = len(y4) // 10
def evrows(m): return (np.flatnonzero(m)[:, None] * 10 + np.arange(10)).ravel()
def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: AUC(yy, (cur * t + X[:, j]) / (t + 1))); cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt
def bag(b):
    r = np.random.default_rng(1000 + b).random(E4) < 0.5; i = evrows(r); return caruana(X4[i], y4[i])
if __name__ == '__main__':
    with mp.Pool(4) as P: ws = P.map(bag, range(16))
    w = np.mean(ws, 0); np.save('ship_w.npy', w); print(np.round(w, 4).tolist())
