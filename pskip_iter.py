import numpy as np
exec(open("pskip_exp.py", encoding="utf-8").read().split('print("--- probability-weighted skips')[0])
print("--- iterated probability-weighted skips ---", flush=True)
M = M0.copy()
for itn in range(1, 5):
    kM = np.linalg.norm(M, axis=1)
    a = np.einsum("rd,rd->r", M[ru], Vi[ri])
    z = log_cd(kM[ru]) - log_cd(np.sqrt(np.maximum(kM[ru] ** 2 + (beta * nb) ** 2 + 2 * beta * a, 1e-12)))
    ez = np.exp(np.minimum(z, 50)); den = np.bincount(rev, weights=ez, minlength=len(T["e_ts"])) + np.exp(c0)
    pk = ez / den[rev]
    Qp = np.zeros_like(Qsum); np.add.at(Qp, ru[skip], Vs[ri[skip]] * pk[skip, None].astype(np.float32))
    M = beta * (Qsum - Qp)
    evaluate(M, f"iteration {itn}")
