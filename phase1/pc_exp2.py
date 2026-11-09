import numpy as np
import pc_exp as E
S, PC, Vs, zero, F32 = E.S, E.PC, E.Vs, E.zero, E.F32
print("--- extra taste dims ---", flush=True)
for ks in ([8], [8, 9], [8, 9, 10], [8, 9, 10, 11]):
    for sc in (0.5, 1.0, 1.5):
        V = np.concatenate([Vs] + [(sc * PC[:, k:k + 1]).astype(F32) for k in ks], 1)
        S.evaluate(V.astype(F32), zero, f"sphere-8 + PC{[k+1 for k in ks]} x{sc}")
