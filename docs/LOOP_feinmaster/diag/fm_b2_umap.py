"""fm-bomb-2 H2: exact per-user MAP of u under the full MNL likelihood (vs the Rocchio / amortized user the team scores with).
Model (items fixed = sphfit at C4): event e of user u, slate j=1..10: P(j) = exp(b u.v_j) / (sum_k exp(b u.v_k) + exp(c)),
P(no click) = exp(c) / (...). Slate-less (warm-up) clicks: log-lik b u.v_i + const (slates random in taste, c constant
across users -> normaliser independent of u). Maximise the concave log-lik over the unit BALL (projected accelerated
gradient, per-user step 1/L_u), score u.v. c re-fitted by 1-D search. Data: events with ts < C4 and history clicks with ts < C4
(warm-up and train-window; the train-window ones coincide with labelled event clicks and are deduplicated to warm-up only).
Leak-free: only labels / clicks strictly before C4 (the pool rows are at or after C4), plus the row's own slate (scoring only).
Usage: python fm_b2_umap.py BETA [WARM_W]
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, load_a1, say, T0, DAY, within_auc
torch.set_num_threads(8)
BETA = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
WW = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in T.files}
V = np.load(f"{_FMR}/data/sphfit_c1737676800_k24_lw.npy").astype(np.float32)
# events pre-C4
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
pe = np.flatnonzero(T["e_ts"] < C4)
eu = torch.from_numpy(T["e_user"][pe].astype(np.int64)); Ce = torch.from_numpy(cand[pe].astype(np.int64))
Ye = torch.from_numpy(yev[pe].astype(np.float32)); anyc = Ye.sum(1)
# warm-up clicks (< T0), dedup over all histories of events < C4 ... and >= C4 (warm-up clicks are pre-C4 information)
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"]))
m = T["h_ts"] < T0
k = np.unique((hu[m] * NI + T["h_item"][m]) * (1 << 22) + (T["h_ts"][m] - T0 + 30 * DAY) // 60)
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
say(f"beta {BETA} warm_w {WW}: events < C4 {len(pe):,} (with click {int((anyc > 0).sum()):,}), warm-up clicks {len(k):,}")
Vt = torch.from_numpy(V)
VC = Vt[Ce]                                     # (E,10,8)
W = torch.zeros(NU, 8).index_add_(0, wu, Vt[wi]) * WW * BETA   # linear term from warm-up clicks
Yv = torch.zeros(NU, 8).index_add_(0, eu, (Ye[:, :, None] * VC).sum(1)) * BETA
nev = torch.bincount(eu, minlength=NU).float()
L = BETA ** 2 * (0.5 * nev + 1e-3)             # per-user Lipschitz bound of the event part (Var of v under softmax <= 1/... crude)

def loglik_grad(U, c):
    z = BETA * torch.einsum("ed,ekd->ek", U[eu], VC)
    zz = torch.cat([z, torch.full((len(z), 1), c)], 1)
    lse = torch.logsumexp(zz, 1)
    p = torch.exp(z - lse[:, None])
    ll = (Ye * z).sum() - lse.sum() + (BETA * WW * (U[wu] * Vt[wi]).sum())
    g = Yv + W - BETA * torch.zeros(NU, 8).index_add_(0, eu, (p[:, :, None] * VC).sum(1))
    return ll, g, lse

def fit(c, U0, iters=300):
    U = U0.clone(); Uprev = U.clone(); tk = 1.0
    for it in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yp = U + ((tk - 1) / tn) * (U - Uprev); tk = tn
        _, g, _ = loglik_grad(Yp, c)
        Un = Yp + g / L[:, None]
        nr = Un.norm(dim=1, keepdim=True); Un = Un / torch.clamp(nr, min=1.0)
        Uprev, U = U, Un
    return U

S0 = Yv + W; U = S0 / (S0.norm(dim=1, keepdim=True) + 1e-9)
c = 1.0
for rnd in range(3):
    U = fit(c, U)
    z = BETA * torch.einsum("ed,ekd->ek", U[eu], VC); lsz = torch.logsumexp(z, 1)
    best = max(np.arange(-3, 12, 0.1), key=lambda cc: float((torch.where(anyc > 0, -torch.logaddexp(lsz, torch.tensor(cc)), cc - torch.logaddexp(lsz, torch.tensor(cc)))).sum()))
    ll, _, _ = loglik_grad(U, best)
    say(f"round {rnd}: c {best:.2f} loglik {float(ll):.0f} |U| median {float(U.norm(dim=1).median()):.3f} frac<0.99 {float((U.norm(dim=1) < 0.99).float().mean()):.3f}")
    c = float(best)
Un = (U / (U.norm(dim=1, keepdim=True) + 1e-9)).numpy()
np.save(f"{_FMR}/data/fm_b2_umap_b{BETA:g}_w{WW:g}.npy", np.c_[U.numpy(), np.full(NU, c, np.float32)])

y, ri, blend, s0 = load_a1()
tu = T["r_user"][ri]; ti = T["r_item"][ri]
Ur = (S0 / (S0.norm(dim=1, keepdim=True) + 1e-9)).numpy()           # clicks-only mean direction (warm + event clicks)
s_map = (Un[tu] * V[ti]).sum(1); s_raw = (U.numpy()[tu] * V[ti]).sum(1); s_mean = (Ur[tu] * V[ti]).sum(1)
for nm, s in (("u_MAP(dir).v", s_map), ("u_MAP(ball).v", s_raw), ("clickmean.v", s_mean), ("A1", s0), ("blend", blend)):
    print(f"   {nm:16s} within {within_auc(s, y):.4f} global {AUC(y, s):.4f} spearman-within vs A1 {spearmanr(cen(s), cen(s0))[0]:+.3f}")
G = Gate(y, s0, len(y) // 10)
G.one(cen(np.random.default_rng(1).standard_normal(len(y))), "noise control")
G.one(cen(s_map), f"u_MAP(dir).v b{BETA:g}")
G.one(cen(s_raw), f"u_MAP(ball).v b{BETA:g}")
G.one(cen(s_mean), "clickmean.v (control)")
G.multi(np.column_stack([cen(s_map), cen(s_mean)]), "multi [map, clickmean]")
