import numpy as np
from softmax_ft import finetune
import base_sweep as BS                     # runs on DATA_DIR (the twin) through pipeline/taste_exp
X, P = BS.X, BS.P
tr = np.load("data_twin_b67/truth.npz"); Vt = tr["V"]
icl = np.bincount(X.li, minlength=P.NI)
def cos_truth(V, d=8):
    Vc = V - V.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:d]
    Ve = Vc @ W.T; Ve /= np.linalg.norm(Ve, axis=1, keepdims=True)
    Uo, _, Wo = np.linalg.svd(Ve.T @ Vt); c = np.einsum("ij,ij->i", Ve @ (Uo @ Wo), Vt)
    return np.median(c), np.median(c[icl < 15])
print("--- item estimators vs truth (twin) ---", flush=True)
args = (BS.items_by_ev[BS.tr], BS.y_by_ev[BS.tr].argmax(1), BS.allH[BS.tr])
for K in (10, 14, 20):
    Vn = X.embed(K, 0.4, 0.35)
    a, r = cos_truth(Vn); print(f"K={K:>2} SVD only:        cos {a:.4f}  rare {r:.4f}   within {BS.sph_auc(Vn):.4f}", flush=True)
    for ep in (4, 8, 14):
        V, _ = finetune(Vn, *args, epochs=ep, log=lambda *x: None)
        a, r = cos_truth(V); print(f"K={K:>2} FT {ep:>2} epochs:    cos {a:.4f}  rare {r:.4f}   within {BS.sph_auc(V):.4f}", flush=True)
