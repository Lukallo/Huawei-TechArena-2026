import numpy as np
from softmax_ft import finetune_sphere, F32
import sphere_exp as S   # reuses evaluate(), V0, mu, W, nrm
X, P, T, c = S.X, S.P, S.T, S.c
allH, _, _ = P.padded_hist(T, np.arange(len(T["e_ts"])))
o = np.argsort(T["r_ev"], kind="stable")
items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
tr = np.where((T["e_ts"] < c) & (y_by_ev.max(1) == 1))[0]
P8 = ((S.V0 - S.mu) @ S.W[:8].T).astype(F32)
zero_b = np.zeros((P.NI, 1), F32)
for radius in (3.0, 4.0):
    print(f"--- sphere fine-tune, radius {radius} ---", flush=True)
    finetune_sphere(P8, items_by_ev[tr], y_by_ev[tr].argmax(1), allH[tr], epochs=6, radius=radius,
                    eval_fn=lambda V: S.evaluate(V, zero_b, "") or "")
