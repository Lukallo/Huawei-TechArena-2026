import sys
import numpy as np
from softmax_ft import finetune_roc, build_A, F32
import taste_exp as X
P, T, c = X.P, X.T, X.c
z = np.load(f"data/ft_c{int(c)}_k12_r0.4_c0.35_e8.npz")
Vn = X.embed(12, 0.4, 0.35)
o = np.argsort(T["r_ev"], kind="stable")
items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
tr = np.where((T["e_ts"] < c) & (y_by_ev.max(1) == 1))[0]
day = ((T["e_ts"][tr] - P.T0) // P.DAY).astype(int)          # 0..5
A_list = [build_A(T, P.L_u, P.L_i, P.L_ts, P.T0 + d * P.DAY, P.NU, P.NI) for d in range(int(day.max()) + 1)]
A_idx = (day, T["e_user"][tr])
A_val = build_A(T, P.L_u, P.L_i, P.L_ts, c, P.NU, P.NI)
ue = T["e_user"][X.evs]
def ev_fn(V, b):
    q = A_val[ue] @ V
    s = np.einsum("rd,rd->r", np.asarray(q, dtype=F32)[X.ev_local], V[X.it]) + b[X.it, 0]
    return f"val within-AUC roc-query {X.within_auc(s):.4f}"
print("old ft vectors with roc query:", ev_fn(z["V"], z["b"]), flush=True)
print("training events", len(tr), flush=True)
for kw in [dict(lr=0.003, epochs=10)]:
    finetune_roc(Vn, items_by_ev[tr], y_by_ev[tr].argmax(1), A_idx, A_list, eval_fn=ev_fn, **kw)
    # warm start from the click-only fine-tuned vectors
    finetune_roc(z["V"] / 3.0, items_by_ev[tr], y_by_ev[tr].argmax(1), A_idx, A_list, eval_fn=ev_fn, b0=z["b"], lr=0.002, epochs=6)
