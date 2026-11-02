"""fm-executor FB2.3: val scores of the joint MAP (U, V on S^7, fit on ts < C4 by docs/LOOP_feinmaster/diag/fm_b2_joint.py)
for every pool row (va_rowidx order = data/fm_pool_rva.npy), residual check over A1 (Gate.one), cohort table, and the
fixed combos A1 + g*cen(u.v_b14) (g = mean of the 3-fold fits) over A1 (r6_rg) and over a1box (box_auto_2).
Leak-free: U, V use events/clicks with ts < C4 only; every pool row is at or after C4; labels only for the gate.
"""
import sys, os
R = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, R); sys.path.insert(0, R + "/docs/LOOP_feinmaster/diag")
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, load_a1, within_auc, T0, DAY
from fm_cohorts import val_cohorts, cohort_table

T = np.load(f"{R}/data/train.npz")
y, ri, blend, s0 = load_a1()
rva = np.load(f"{R}/data/fm_pool_rva.npy"); assert (rva == ri).all()
ru, rit, rev = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64), T["r_ev"][ri]
e_ts, e_user = T["e_ts"], T["e_user"]
# index checks: rows grouped 10 per event, row user == event user, all pool events at/after C4
assert (rev.reshape(-1, 10) == rev.reshape(-1, 10)[:, :1]).all()
assert (e_user[rev] == ru).all(); assert (e_ts[rev] >= T0 + 4 * DAY).all()
print(f"pool rows {len(ri)}, events {len(ri)//10}, users {len(np.unique(ru))}, min ts-C4 {(e_ts[rev].min()-T0-4*DAY)/3600:.2f} h", flush=True)

S = {}
for b in (14, 9):
    U = np.load(f"{R}/data/fm_b2_joint_b{b}_U.npy"); V = np.load(f"{R}/data/fm_b2_joint_b{b}_V.npy")
    Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9); Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    s = (Un[ru] * Vn[rit]).sum(1).astype(np.float64)
    np.save(f"{R}/data/fm_joint_b{b}_va.npy", s); S[b] = s
    print(f"b{b}: within {within_auc(s, y):.4f} global {AUC(y, s):.4f} rho-within vs A1 {spearmanr(cen(s), cen(s0))[0]:+.3f}"
          f" | zero-norm users among pool {int((np.linalg.norm(U, axis=1)[ru] < 1e-6).sum())} rows", flush=True)

G = Gate(y, s0, len(y) // 10)
G.one(cen(np.random.default_rng(1).standard_normal(len(y))), "noise control")
d14, g14, oof14 = G.one(cen(S[14]), "reproduce: joint dir u.v b14 over A1")
d9, g9, _ = G.one(cen(S[9]), "joint dir u.v b9 over A1")
g = float(np.mean(g14)); combo = s0 + g * cen(S[14])
np.save(f"{R}/data/fm_a1joint14_va.npy", combo); print(f"A1 + {g:.4f}*cen(b14) -> data/fm_a1joint14_va.npy", flush=True)

# box pool A1 column
sb = np.load(f"{R}/data/fm_a1box_va.npy")
Gb = Gate(y, sb, len(y) // 10)
db, gb, _ = Gb.one(cen(S[14]), "joint dir u.v b14 over a1box")
gbm = float(np.mean(gb)); np.save(f"{R}/data/fm_a1boxjoint14_va.npy", sb + gbm * cen(S[14]))
print(f"a1box + {gbm:.4f}*cen(b14) -> data/fm_a1boxjoint14_va.npy", flush=True)

coh, _ = val_cohorts({k: T[k] for k in ("r_ev", "e_user", "e_ts", "h_off", "r_user")}, ri)
for line in cohort_table(y, {"A1": s0, "j14": S[14], "A1+j14oof": oof14}, coh):
    print(line, flush=True)
