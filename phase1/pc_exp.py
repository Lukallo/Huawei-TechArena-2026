import numpy as np
from scipy.stats import kurtosis, spearmanr
import sphere_exp as S
X, P, T, c, F32 = S.X, S.P, S.T, S.c, S.F32
V0 = S.V0; mu = V0.mean(0); W = np.linalg.svd(V0 - mu, full_matrices=False)[2]
PC = (V0 - mu) @ W.T
iclk = np.bincount(X.li, minlength=P.NI); m = T["r_ts"] < c
imp = np.bincount(T["r_item"][m], minlength=P.NI); clk = np.bincount(T["r_item"][m], weights=T["r_click"][m], minlength=P.NI)
ictr = (clk + 20 * 0.063) / (imp + 20)
print("--- leftover components ---", flush=True)
for k in range(8, 12):
    v = PC[:, k]
    print(f"PC{k+1}: kurtosis {kurtosis(v):+.2f}  spearman vs log-clicks {spearmanr(v, np.log1p(iclk))[0]:+.3f}  vs item CTR {spearmanr(v, ictr)[0]:+.3f}  vs item bias {spearmanr(v, S.b[:, 0])[0]:+.3f}")
# does any leftover component add to the sphere score as an item-level effect?
Vc_ = V0 - mu; Vs = Vc_ @ W[:8].T; Vs = (Vs / np.linalg.norm(Vs, axis=1, keepdims=True) * np.median(S.nrm)).astype(F32)
zero = np.zeros((P.NI, 1), F32)
S.evaluate(Vs, zero, "sphere-8, no bias")
for k in range(8, 12):
    for w in (-0.5, 0.5):
        S.evaluate(Vs, (w * PC[:, k:k + 1] / PC[:, k].std()).astype(F32), f"  + {w:+.1f} * PC{k+1} as item effect")
# does a leftover component interact with taste? keep it as a 9th coordinate unnormalised
for k in range(8, 12):
    V9 = np.concatenate([Vs, (PC[:, k:k + 1]).astype(F32)], 1)
    S.evaluate(V9.astype(F32), zero, f"  sphere-8 + raw PC{k+1} as extra taste dim")
