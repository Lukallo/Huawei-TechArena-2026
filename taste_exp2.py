import sys
import numpy as np
from taste_exp import *  # noqa

def full_log_cos(Vn, scale_s=None):
    """User taste = mean of item vectors over ALL the user's clicks in the log before c (+ own history)."""
    ue = T["e_user"][evs]
    Q = np.zeros((P.NU, Vn.shape[1]), np.float32)
    np.add.at(Q, lu, Vn[li])
    q = Q[ue]
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-9
    return np.einsum("rd,rd->r", q[ev_local], Vn[it])

if __name__ == "__main__":
  base = embed(12, 0.5, 0.25)
  print("hist-20 uniform:", round(within_auc(hq_cos(base, 1.0)), 4))
  print("full-log uniform:", round(within_auc(full_log_cos(base)), 4), flush=True)
  for r, cc in [(0.5, 0.15), (0.5, 0.35), (0.4, 0.25), (0.6, 0.25), (0.6, 0.35), (0.4, 0.15)]:
      Vn = embed(12, r, cc)
      print(f"row{r} col{cc}: hist {within_auc(hq_cos(Vn, 1.0)):.4f} full {within_auc(full_log_cos(Vn)):.4f}", flush=True)
