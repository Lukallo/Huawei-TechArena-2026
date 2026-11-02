"""fm-discoverer round 6: joint-MAP-adjacent variants of A2 (fm_b2_joint.py, beta 14, OUTER 2, sphfit start, same code path).
  python fm_d6_joint.py MODE [ARG]
  base             A2 reproduction (reference column for the same harness)
  expo  [W]        exposure term inside the MNL utility: z = B u.v + a * x_ui, x = A1's ex_cos (impression SVD at C4, user exposure
                   profile = mean item exposure coords over the user's impressions < C4); a fitted jointly (Newton) each block.
                   Warm-up clicks also get a * x (slate-less, exposure known). Score = dir u.v (taste net of exposure) and full utility.
  cfit             outside option inside the likelihood: c_e = c + d[time_bucket, day_type] (8 groups) fitted jointly (Newton).
  cuser [LAM]      per-user outside option c_u = c + d_u, Gaussian prior LAM d_u^2 / 2, fitted jointly.
  prior [LAM]      Gaussian prior on U toward the impression-Rocchio direction m_u (mean V over the user's slate items < C4),
                   strength B^2 * LAM per user (dominates for light users only).
Leak-free: events, slates, labels with ts < C4 + history clicks h_ts < T0; pool rows are at/after C4; labels only in the gates.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np, torch
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, load_a1, say, T0, DAY, within_auc
from fm_cohorts import val_cohorts, cohort_table
torch.set_num_threads(int(_os.environ.get("N_THREADS", 6)))
MODE = sys.argv[1]; ARG = float(sys.argv[2]) if len(sys.argv) > 2 else None
B, OUTER = 14.0, 2
C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
TAG = f"{MODE}{'' if ARG is None else f'{ARG:g}'}"
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in T.files}
V = torch.from_numpy(np.load(f"{_FMR}/data/sphfit_c1737676800_k24_lw.npy").astype(np.float32))
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
pe = np.flatnonzero(T["e_ts"] < C4)
eu_np = T["e_user"][pe].astype(np.int64)
eu = torch.from_numpy(eu_np); Ce = torch.from_numpy(cand[pe].astype(np.int64))
Ye = torch.from_numpy(yev[pe].astype(np.float32)); anyc = Ye.sum(1); Cf = Ce.reshape(-1)
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"])); m = T["h_ts"] < T0
k = np.unique((hu[m] * NI + T["h_item"][m]) * (1 << 22) + (T["h_ts"][m] - T0 + 30 * DAY) // 60)
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
nev = torch.bincount(eu, minlength=NU).float(); nimp = torch.bincount(Cf, minlength=NI).float()
Lu = B ** 2 * (0.5 * nev + 1e-3); Li = B ** 2 * (0.25 * nimp + 1e-3)
E = len(pe); say(f"{TAG}: events < C4 {E:,}, warm-up keys {len(wu):,}")
y, ri, blend, sA1 = load_a1(); tu = T["r_user"][ri].astype(np.int64); ti = T["r_item"][ri].astype(np.int64)
s0 = np.load(f"{_FMR}/data/fm_a1joint14_va.npy"); j14 = np.load(f"{_FMR}/data/fm_joint_b14_va.npy")

# ---- per-event / per-row extras -------------------------------------------------------------------------------------
X = torch.zeros(E, 10); Xw = torch.zeros(len(wu)); a = 0.0      # exposure term
cvec = torch.full((E,), 3.5)                                       # outside option per event
mU = None; LAM = 0.0
if MODE == "expo":
    r_ts = T["e_ts"][T["r_ev"]]; mb = r_ts < C4
    bu, bi = T["r_user"][mb].astype(np.int64), T["r_item"][mb].astype(np.int64)
    key = np.unique(bu * NI + bi); Mu, Mi = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Mu), np.float32), (Mu, Mi)), shape=(NU, NI))
    rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(rr, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
    _, s_, Vt = svds(Mn.astype(np.float64), k=24, random_state=0); oo = np.argsort(-s_)
    Fi = Vt[oo].T * np.sqrt(s_[oo]); Fi = (Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
    nb = np.bincount(bu, minlength=NU).astype(np.float32); Pb = np.zeros((NU, 24), np.float32); np.add.at(Pb, bu, Fi[bi])
    Pn = Pb[:, 1:] / (np.linalg.norm(Pb[:, 1:], axis=1, keepdims=True) + 1e-9)
    xe = (Pn[eu_np][:, None, :] * Fi[cand[pe]][:, :, 1:]).sum(2)              # (E,10) ex_cos for training events
    X = torch.from_numpy(((xe - xe.mean(1, keepdims=True)) / xe.std()).astype(np.float32))   # within-slate centred, unit sd
    xw = (Pn[wu.numpy()] * Fi[wi.numpy()][:, 1:]).sum(1); Xw = torch.from_numpy(((xw - xe.mean()) / xe.std()).astype(np.float32))
    if ARG == 0: Xw = Xw * 0
    # target rows: A1-style ex_cos (profile incl. own slate)
    fi = Fi[ti]; own = fi.reshape(-1, 10, 24).sum(1)
    pu = (Pb[tu] + np.repeat(own, 10, 0)) / (nb[tu] + 10)[:, None]
    xt = (pu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(pu[:, 1:], axis=1) + 1e-9)
    del M, Mn; say(f"exposure coords done; train x sd {xe.std():.4f}")
if MODE in ("cfit", "cuser"):
    grp = torch.from_numpy((T["e_tb"][pe].astype(np.int64) * 2 + T["e_dt"][pe]) if MODE == "cfit" else eu_np)
    ng = 8 if MODE == "cfit" else NU; d = torch.zeros(ng); LAMc = 0.0 if MODE == "cfit" else (ARG if ARG is not None else 2.0)
if MODE == "prior":
    LAM = ARG if ARG is not None else 0.5
    Vs = V / V.norm(dim=1, keepdim=True)
    Mm = torch.zeros(NU, 8).index_add_(0, eu, Vs[Ce].sum(1)); mU = Mm / (Mm.norm(dim=1, keepdim=True) + 1e-9)

def util(U, V):
    return B * torch.einsum("ed,ekd->ek", U[eu], V[Ce]) + a * X

def probs(U, V):
    z = util(U, V)
    lse = torch.logsumexp(torch.cat([z, cvec[:, None]], 1), 1)
    return z, lse, torch.exp(z - lse[:, None])

def ll(U, V):
    z, lse, _ = probs(U, V)
    return float((Ye * z).sum() + ((1 - anyc) * cvec).sum() - lse.sum() + B * (U[wu] * V[wi]).sum() + a * Xw.sum())

def fit_a():
    """Newton on the exposure coefficient a (concave in a). Warm-up term a*x is slate-less: no normaliser, so it is
    only a linear tilt; include it (it is part of the likelihood as written in b2: b u.v + a x)."""
    global a
    for _ in range(6):
        z, lse, p = probs(U, V)
        g = float((Ye * X).sum() - (p * X).sum() + Xw.sum())
        px = (p * X).sum(1); h = float((p * X * X).sum() - (px * px).sum())
        a += g / max(h, 1e-6)
    say(f"   a = {a:.4f}")

def fit_c():
    global cvec, d
    for _ in range(6):
        z, lse, p = probs(U, V); p0 = torch.exp(cvec - lse)
        g = torch.zeros(ng).index_add_(0, grp, (1 - anyc) - p0) - LAMc * d
        h = torch.zeros(ng).index_add_(0, grp, p0 * (1 - p0)) + LAMc + 1e-6
        if MODE == "cfit":   # common c free: d unpenalised per group
            d = d + g / h
        else:
            d = d + g / h
        cvec = 3.5 + d[grp]
    if MODE == "cfit": say(f"   c by tb*2+dt: {np.round((3.5 + d).numpy(), 3)}")
    else: say(f"   c_u: mean {float(d.mean()) + 3.5:.3f} sd {float(d.std()):.3f}, sd over users with >= 5 events {float(d[nev >= 5].std()):.3f}")

def step_block(U, V, which, iters=150):
    Xb = (U if which == "u" else V).clone(); Xp = Xb.clone(); tk = 1.0
    Lx = Lu + B ** 2 * LAM if which == "u" else Li
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = Xb + ((tk - 1) / tn) * (Xb - Xp); tk = tn
        Uc, Vc = (Yb, V) if which == "u" else (U, Yb)
        z, lse, p = probs(Uc, Vc); r = (Ye - p)
        if which == "u":
            g = B * torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + B * torch.zeros(NU, 8).index_add_(0, wu, Vc[wi])
            if mU is not None: g = g - B ** 2 * LAM * (Yb - mU)
            Xn = Yb + g / Lx[:, None]
        else:
            g = B * torch.zeros(NI, 8).index_add_(0, Cf, (r[:, :, None] * Uc[eu][:, None, :]).reshape(-1, 8)) + B * torch.zeros(NI, 8).index_add_(0, wi, Uc[wu])
            Xn = Yb + g / Lx[:, None]
        Xn = Xn / torch.clamp(Xn.norm(dim=1, keepdim=True), min=1.0); Xp, Xb = Xb, Xn
    return Xb

S0 = torch.zeros(NU, 8).index_add_(0, wu, V[wi]) + torch.zeros(NU, 8).index_add_(0, eu, (Ye[:, :, None] * V[Ce]).sum(1))
U = S0 / (S0.norm(dim=1, keepdim=True) + 1e-9)
for it in range(OUTER):
    if MODE == "expo": fit_a()
    if MODE in ("cfit", "cuser"): fit_c()
    U = step_block(U, V, "u"); say(f"outer {it} after U: loglik {ll(U, V):.0f}")
    V = step_block(U, V, "v"); say(f"outer {it} after V: loglik {ll(U, V):.0f}")
if MODE == "expo": fit_a()
if MODE in ("cfit", "cuser"): fit_c()
Un = U / (U.norm(dim=1, keepdim=True) + 1e-9); Vn = V / (V.norm(dim=1, keepdim=True) + 1e-9)
s = (Un[tu] * Vn[ti]).sum(1).numpy().astype(np.float64)
print(f"   {TAG} dir within {within_auc(s, y):.4f} global {AUC(y, s):.4f} | corr vs j14 {np.corrcoef(s, j14)[0, 1]:.4f} "
      f"within-rho vs j14 {np.corrcoef(cen(s), cen(j14))[0, 1]:.4f}", flush=True)
np.save(f"{_FMR}/data/fm_d6_{TAG}_va.npy", s); say(f"wrote data/fm_d6_{TAG}_va.npy (pool row order)")
GA = Gate(y, sA1, len(y) // 10)
print("over A1 (A2 reference: j14 +0.000289):", flush=True)
GA.one(cen(j14), "j14 (A2 column) over A1")
GA.one(cen(s), f"{TAG} dir u.v over A1")
G = Gate(y, s0, len(y) // 10)
print("over A1 + A2 (s0 = fm_a1joint14_va):", flush=True)
G.one(cen(np.random.default_rng(1).standard_normal(len(y))), "noise control")
G.one(cen(s), f"{TAG} dir u.v over A1+A2")
dd = cen(s) - cen(j14); G.one(dd / dd.std(), f"{TAG} replace: cen(new) - cen(j14)")
if MODE == "expo":
    full = B * s + a * (xt - xe.mean()) / xe.std()
    G.one(cen(full), f"{TAG} full utility B u.v + a x over A1+A2")
    G.one(cen(xt), "A1-style ex_cos alone over A1+A2 (sanity)")
if MODE in ("cfit", "cuser") or MODE == "base":
    pass
coh, _ = val_cohorts(T, ri)
_, _, oof = G.one(cen(s), f"{TAG} (for cohorts)")
for line in cohort_table(y, {"A1+A2": s0, "+new": oof}, coh): print("   " + line, flush=True)
