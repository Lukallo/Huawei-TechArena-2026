"""fm-bomb-2 H3 follow-up: joint-MAP u.v columns at several beta, together (L2 logistic over A1) and pairwise, same 4 folds.
Reads data/fm_b2_joint_b{B}_{U,V}.npy written by fm_b2_joint.py (pre-C4 data only)."""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np
from fm_d3_common import Gate, cen, load_a1, say
T = np.load(f"{_FMR}/data/train.npz"); ru, rit = T["r_user"], T["r_item"]
y, ri, blend, s0 = load_a1(); tu, ti = ru[ri], rit[ri]
G = Gate(y, s0, len(y) // 10)
Z = {}
for b in sys.argv[1:]:
    U = np.load(f"{_FMR}/data/fm_b2_joint_b{b}_U.npy"); V = np.load(f"{_FMR}/data/fm_b2_joint_b{b}_V.npy")
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9; V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    Z[b] = cen((U[tu] * V[ti]).sum(1)); G.one(Z[b], f"joint b{b}")
ks = list(Z)
G.one(cen(sum(Z.values())), "sum of all betas")
G.multi(np.column_stack([Z[k] for k in ks]), "multi all betas", lam=1000.0)
