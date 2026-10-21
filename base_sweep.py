import numpy as np
from softmax_ft import finetune
import taste_exp as X
P, T, c = X.P, X.T, X.c
F32 = np.float32
allH, _, _ = P.padded_hist(T, np.arange(len(T["e_ts"])))
o = np.argsort(T["r_ev"], kind="stable")
items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
tr = np.where((T["e_ts"] < c) & (y_by_ev.max(1) == 1))[0]
ue, it = T["e_user"][X.evs], X.it
cntu = np.bincount(X.lu, minlength=P.NU)[:, None]
m = (T["r_ts"] < c) & (T["r_click"] == 0); su, si = T["r_user"][m], T["r_item"][m]
ns = np.bincount(su, minlength=P.NU)[:, None].astype(F32)
def sph_auc(V, d=8):
    Vc = V - V.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:d]
    Vs = Vc @ W.T; Vs = (Vs / np.linalg.norm(Vs, axis=1, keepdims=True)).astype(F32)
    Qa = np.zeros((P.NU, d), F32); np.add.at(Qa, X.lu, Vs[X.li]); Qa /= np.maximum(cntu, 1)
    Qb = np.zeros((P.NU, d), F32); np.add.at(Qb, su, Vs[si]); Qb /= np.maximum(ns, 1)
    return X.within_auc(np.einsum("rd,rd->r", (Qa - 0.8 * (ns / (ns + 50)) * Qb)[ue][X.ev_local], Vs[it]))
if __name__ == "__main__":
  for K in (12, 14, 16, 20, 24):
      Vn = X.embed(K, 0.4, 0.35)
      V, b = finetune(Vn, items_by_ev[tr], y_by_ev[tr].argmax(1), allH[tr], epochs=8, log=lambda *a: None)
      print(f"base K={K:>2}: sphere-8 within-AUC {sph_auc(V):.4f}   (sphere-9 {sph_auc(V, 9):.4f})", flush=True)
