"""A2b (coordinator copy of diag/fm_b2_joint.py, adds SEED/NOISE random restarts and writes pool-order scores; no U/V caches).
fm-bomb-2 H3: full JOINT MAP of the DGP (users AND items free on the unit ball, exact MNL + constant outside option,
slate-less warm-up clicks as b u.v), alternating concave projected-gradient blocks from the sphfit start. The team's
sphfit keeps users as an amortised Rocchio function of V; H2 showed exact user MAP == click mean given sphfit V.
Leak-free: events and clicks with ts < C4 only; pool rows are at or after C4. Usage: python fm_b2_joint.py BETA OUTER
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, load_a1, say, T0, DAY, within_auc
torch.set_num_threads(8)
B = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0; OUTER = int(sys.argv[2]) if len(sys.argv) > 2 else 4
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0; NOISE = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
torch.set_num_threads(int(_os.environ.get("N_THREADS", 3)))
TAG = f"b{B:g}_o{OUTER}_s{SEED}_n{NOISE:g}"
C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in T.files}
V = torch.from_numpy(np.load(f"{_FMR}/data/sphfit_c1737676800_k24_lw.npy").astype(np.float32))
if NOISE > 0:  # random restart: perturb the sphfit start, renormalise to the unit sphere
    _g = torch.Generator().manual_seed(SEED); V = V + NOISE * torch.randn(V.shape, generator=_g); V = V / V.norm(dim=1, keepdim=True)
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
pe = np.flatnonzero(T["e_ts"] < C4)
eu = torch.from_numpy(T["e_user"][pe].astype(np.int64)); Ce = torch.from_numpy(cand[pe].astype(np.int64))
Ye = torch.from_numpy(yev[pe].astype(np.float32)); anyc = Ye.sum(1); Cf = Ce.reshape(-1)
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"])); m = T["h_ts"] < T0
k = np.unique((hu[m] * NI + T["h_item"][m]) * (1 << 22) + (T["h_ts"][m] - T0 + 30 * DAY) // 60)
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
nev = torch.bincount(eu, minlength=NU).float(); nimp = torch.bincount(Cf, minlength=NI).float()
Lu = B ** 2 * (0.5 * nev + 1e-3); Li = B ** 2 * (0.25 * nimp + 1e-3)
c = 3.5

def probs(U, V):
    z = B * torch.einsum("ed,ekd->ek", U[eu], V[Ce])
    lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), c)], 1), 1)
    return z, lse, torch.exp(z - lse[:, None])

def ll(U, V):
    z, lse, _ = probs(U, V)
    return float((Ye * z).sum() - lse.sum() + B * (U[wu] * V[wi]).sum())

def step_block(U, V, which, iters=150):
    X = (U if which == "u" else V).clone(); Xp = X.clone(); tk = 1.0
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = X + ((tk - 1) / tn) * (X - Xp); tk = tn
        Uc, Vc = (Yb, V) if which == "u" else (U, Yb)
        z, lse, p = probs(Uc, Vc); r = (Ye - p)                     # (E,10)
        if which == "u":
            g = B * torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + B * torch.zeros(NU, 8).index_add_(0, wu, Vc[wi])
            Xn = Yb + g / Lu[:, None]
        else:
            g = B * torch.zeros(NI, 8).index_add_(0, Cf, (r[:, :, None] * Uc[eu][:, None, :]).reshape(-1, 8)) + B * torch.zeros(NI, 8).index_add_(0, wi, Uc[wu])
            Xn = Yb + g / Li[:, None]
        Xn = Xn / torch.clamp(Xn.norm(dim=1, keepdim=True), min=1.0); Xp, X = X, Xn
    return X

S0 = torch.zeros(NU, 8).index_add_(0, wu, V[wi]) + torch.zeros(NU, 8).index_add_(0, eu, (Ye[:, :, None] * V[Ce]).sum(1))
U = S0 / (S0.norm(dim=1, keepdim=True) + 1e-9)
y, ri, blend, s0 = load_a1(); tu = torch.from_numpy(T["r_user"][ri].astype(np.int64)); ti = torch.from_numpy(T["r_item"][ri].astype(np.int64))
G = Gate(y, s0, len(y) // 10)
V0 = V.clone()
for it in range(OUTER):
    U = step_block(U, V, "u"); say(f"outer {it} after U: loglik {ll(U, V):.0f}")
    V = step_block(U, V, "v"); say(f"outer {it} after V: loglik {ll(U, V):.0f}  |V| median {float(V.norm(dim=1).median()):.3f} cos(V,V0) mean {float((V * V0).sum(1).div(V.norm(dim=1)).mean()):.3f}")
    Un = U / (U.norm(dim=1, keepdim=True) + 1e-9); Vn = V / (V.norm(dim=1, keepdim=True) + 1e-9)
    s = (Un[tu] * Vn[ti]).sum(1).numpy(); s2 = (U[tu] * V[ti]).sum(1).numpy()
    print(f"   joint dir within {within_auc(s, y):.4f} global {AUC(y, s):.4f} | ball within {within_auc(s2, y):.4f} | rho-within vs A1 {spearmanr(cen(s), cen(s0))[0]:+.3f}", flush=True)
np.save(f"{_FMR}/data/fm_a2b_{TAG}_va.npy", s.astype(np.float64)); say(f"wrote data/fm_a2b_{TAG}_va.npy (pool row order, unit-norm cos)")
G.one(cen(np.random.default_rng(1).standard_normal(len(y))), "noise control")
G.one(cen(s), f"joint MAP dir u.v b{B:g}")
G.one(cen(s2), f"joint MAP ball u.v b{B:g}")
