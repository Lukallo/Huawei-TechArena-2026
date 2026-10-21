import numpy as np
from softmax_ft import finetune, finetune_subspace
import base_sweep as BS   # data setup + sph_auc()
X = BS.X
Vn = X.embed(14, 0.4, 0.35)
args = (BS.items_by_ev[BS.tr], BS.y_by_ev[BS.tr].argmax(1), BS.allH[BS.tr])
runs = []
for sd in (0, 1, 2):
    V, _ = finetune(Vn, *args, epochs=8, seed=sd, log=lambda *a: None); runs.append(V)
    print(f"seed {sd}: sphere-8 within-AUC {BS.sph_auc(V):.4f}", flush=True)
print(f"average of 3 seeds:      {BS.sph_auc(np.mean(runs, 0)):.4f}", flush=True)
print(f"average of 2 seeds:      {BS.sph_auc(np.mean(runs[:2], 0)):.4f}", flush=True)
for lam in (0.3, 1.0, 3.0):
    V, _ = finetune_subspace(Vn, *args, epochs=8, lam_max=lam, log=lambda *a: None)
    print(f"subspace-penalised lam_max={lam}: sphere-8 within-AUC {BS.sph_auc(V):.4f}", flush=True)
