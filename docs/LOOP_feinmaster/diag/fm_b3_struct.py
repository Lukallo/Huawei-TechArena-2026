"""fm-bomb-3: structural misspecification tests of the joint MAP (fm_b2_joint.py, beta 14), warm-started from its vectors.
Modes (argv[1]):
  mix EPS     H1 accidental-click mixture: P(k) = (1-eps) MNL_k + eps * a/10, P(none) = (1-eps) MNL_0 + eps (1-a);
              a robust likelihood that discounts taste-inconsistent clicks when estimating U and V.
  rad KAPPA   H2 item scale: item vectors free in the ball of radius 3 with prior -0.5 kappa (|v|-1)^2 (item temperature).
  drift       H3 taste drift: with the other side fixed at joint b14, refit V (and U) on day-0/1 vs day-2/3 events and on
              random event halves; compare cross-half cosine agreement (time split < random split => drift).
Leak-free: only events with ts < C4 and history clicks with ts < T0 (warm-up) are fitted; pool rows are at or after C4.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, load_a1, say, T0, DAY, within_auc
torch.set_num_threads(8)
MODE = sys.argv[1]; PAR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
B = 14.0; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000; c = 3.5
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in T.files}
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
pe = np.flatnonzero(T["e_ts"] < C4); ets = T["e_ts"][pe]
EU = torch.from_numpy(T["e_user"][pe].astype(np.int64)); CE = torch.from_numpy(cand[pe].astype(np.int64))
YE = torch.from_numpy(yev[pe].astype(np.float32))
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"])); m = T["h_ts"] < T0
k = np.unique((hu[m] * NI + T["h_item"][m]) * (1 << 22) + (T["h_ts"][m] - T0 + 30 * DAY) // 60)
WU = torch.from_numpy(k // (NI * (1 << 22))); WI = torch.from_numpy((k // (1 << 22)) % NI)
U0 = torch.from_numpy(np.load(f"{_FMR}/data/fm_b2_joint_b14_U.npy")); V0 = torch.from_numpy(np.load(f"{_FMR}/data/fm_b2_joint_b14_V.npy"))
arate = float(YE.sum() / len(YE))


def nll(U, V, eu, Ce, Ye, wu, wi, eps):
    z = B * torch.einsum("ed,ekd->ek", U[eu], V[Ce])
    lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), c)], 1), 1)
    if eps <= 0:
        ll = (Ye * z).sum() - lse.sum()
    else:
        p = torch.exp(z - lse[:, None]); p0 = torch.exp(c - lse)
        pk = ((1 - eps) * p + eps * arate / 10)
        pn = (1 - eps) * p0 + eps * (1 - arate)
        hc = Ye.sum(1)
        ll = (Ye * torch.log(pk)).sum() + ((1 - hc) * torch.log(pn)).sum()
    if wu is not None:
        ll = ll + B * (U[wu] * V[wi]).sum()
    return -ll


def fit(U, V, which, sel=None, eps=0.0, R=1.0, kappa=0.0, warm=True, iters=150):
    eu, Ce, Ye = (EU, CE, YE) if sel is None else (EU[sel], CE[sel], YE[sel])
    wu, wi = (WU, WI) if warm else (None, None)
    if which == "u":
        L = B ** 2 * (0.5 * torch.bincount(eu, minlength=NU).float() + 1e-3)
    else:
        L = B ** 2 * (0.25 * torch.bincount(Ce.reshape(-1), minlength=NI).float() + 1e-3) + kappa
    X = (U if which == "u" else V).clone(); Xp = X.clone(); tk = 1.0
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = (X + ((tk - 1) / tn) * (X - Xp)).detach().requires_grad_(True); tk = tn
        f = nll(Yb, V, eu, Ce, Ye, wu, wi, eps) if which == "u" else nll(U, Yb, eu, Ce, Ye, wu, wi, eps)
        if kappa > 0 and which == "v":
            f = f + 0.5 * kappa * ((Yb.norm(dim=1) - 1) ** 2).sum()
        g, = torch.autograd.grad(f, Yb)
        Xn = (Yb - g / L[:, None]).detach()
        Xn = Xn / torch.clamp(Xn.norm(dim=1, keepdim=True) / R, min=1.0); Xp, X = X, Xn
    return X


y, ri, blend, s0 = load_a1(); tu = torch.from_numpy(T["r_user"][ri].astype(np.int64)); ti = torch.from_numpy(T["r_item"][ri].astype(np.int64))
G = Gate(y, s0, len(y) // 10)
s1 = np.load(f"{_FMR}/data/fm_a1joint14_va.npy"); G1 = Gate(y, s1, len(y) // 10)
sj = (U0[tu] * V0[ti]).sum(1).numpy()
say(f"joint b14 baseline within {within_auc(sj, y):.4f}; a-rate {arate:.3f}")


def report(U, V, tag):
    s = (U[tu] * V[ti]).sum(1).numpy(); sd = (U[tu] * (V / V.norm(dim=1, keepdim=True).clamp(min=1e-9))[ti]).sum(1).numpy()
    print(f"  {tag}: within {within_auc(s, y):.4f} (dir {within_auc(sd, y):.4f}) global {AUC(y, s):.4f} | rho-within vs blend "
          f"{spearmanr(cen(s), cen(blend))[0]:+.3f} vs joint14 {spearmanr(cen(s), cen(sj))[0]:+.3f}", flush=True)
    G.one(cen(s), f"{tag} over A1")
    G1.one(cen(s), f"{tag} over A1+joint14")
    G1.one(cen(s - sj), f"{tag} minus joint14, over A1+joint14")
    return s


if MODE == "mix" or MODE == "rad":
    eps = PAR if MODE == "mix" else 0.0; kap = PAR if MODE == "rad" else 0.0; R = 3.0 if MODE == "rad" else 1.0
    G1.one(cen(np.random.default_rng(1).standard_normal(len(y))), "noise control over A1+joint14")
    U, V = U0.clone(), V0.clone()
    for it in range(2):
        U = fit(U, V, "u", eps=eps); V = fit(U, V, "v", eps=eps, R=R, kappa=kap)
        with torch.no_grad():
            say(f"outer {it}: nll {float(nll(U, V, EU, CE, YE, WU, WI, eps)):.0f} |V| q05/50/95 {np.round(np.quantile(V.norm(dim=1).numpy(), [.05, .5, .95]), 3)} cos(V,V0) {float((V * V0).sum(1).div(V.norm(dim=1).clamp(min=1e-9)).mean()):.3f}")
    # held-out within-event log-lik on the val pool (clicked events) for the model's own eps, to compare specifications
    with torch.no_grad():
        Ue, Ve = U[tu].reshape(-1, 10, 8), V[ti].reshape(-1, 10, 8)
        z = B * (Ue * Ve).sum(2); Y = torch.from_numpy(y.reshape(-1, 10).astype(np.float32)); hc = Y.sum(1) == 1
        for e2 in [0.0, 0.05, 0.1, 0.2, 0.3]:
            for bb in [0.5, 0.75, 1.0]:
                p = torch.softmax(bb * z[hc], 1); p = (1 - e2) * p + e2 / 10
                print(f"   val within-ll eps {e2:.2f} beta x{bb}: {float((Y[hc] * torch.log(p)).sum(1).mean()):.4f}", flush=True)
    tag = f"mix eps{eps:g}" if MODE == "mix" else f"rad kappa{kap:g}"
    report(U, V, tag)
    if MODE == "rad":
        nrm = V.norm(dim=1).numpy()
        G1.one(cen(nrm[ti.numpy()]), "item norm alone, over A1+joint14")
    np.save(f"{_FMR}/data/fm_b3_{MODE}{PAR:g}_va.npy", (U[tu] * V[ti]).sum(1).numpy())

if MODE == "drift":
    day = (ets - T0) // DAY
    rng = np.random.default_rng(0); rnd = rng.integers(0, 2, len(pe))
    nimp = torch.bincount(CE.reshape(-1), minlength=NI).numpy(); ncl = torch.bincount(CE[YE > 0], minlength=NI).numpy()
    ucl = torch.bincount(EU[YE.sum(1) > 0], minlength=NU).numpy()
    res = {}
    for name, a in [("time d0-1 vs d2-3", day <= 1), ("random halves", rnd == 0)]:
        A, Bm = torch.from_numpy(np.flatnonzero(a)), torch.from_numpy(np.flatnonzero(~a))
        VA = fit(U0, V0 * 0 + V0.mean(0) * 0 + torch.randn(NI, 8, generator=torch.Generator().manual_seed(0)) * 0.01, "v", sel=A, warm=False, iters=300)
        VB = fit(U0, V0 * 0 + torch.randn(NI, 8, generator=torch.Generator().manual_seed(1)) * 0.01, "v", sel=Bm, warm=False, iters=300)
        UA = fit(U0 * 0 + torch.randn(NU, 8, generator=torch.Generator().manual_seed(2)) * 0.01, V0, "u", sel=A, warm=False, iters=300)
        UB = fit(U0 * 0 + torch.randn(NU, 8, generator=torch.Generator().manual_seed(3)) * 0.01, V0, "u", sel=Bm, warm=False, iters=300)
        cv = ((VA * VB).sum(1) / (VA.norm(dim=1) * VB.norm(dim=1)).clamp(min=1e-9)).numpy()
        cu = ((UA * UB).sum(1) / (UA.norm(dim=1) * UB.norm(dim=1)).clamp(min=1e-9)).numpy()
        cuA = (UA.norm(dim=1) > 0.05).numpy() & (UB.norm(dim=1) > 0.05).numpy()
        # item agreement in bins of total clicks, user agreement in bins of total clicked events
        for lo, hi in [(5, 10), (10, 20), (20, 40), (40, 10 ** 9)]:
            mm = (ncl >= lo) & (ncl < hi)
            print(f"  {name:20s} items clicks [{lo},{hi}) n {mm.sum():6d}: mean cos(VA,VB) {cv[mm].mean():.4f}", flush=True)
        for lo, hi in [(4, 8), (8, 16), (16, 10 ** 9)]:
            mm = (ucl >= lo) & (ucl < hi) & cuA
            print(f"  {name:20s} users clicks [{lo},{hi}) n {mm.sum():6d}: mean cos(UA,UB) {cu[mm].mean():.4f}", flush=True)
        # forward prediction of the val pool by each half's items (U fixed): later half should win if items drift
        sA = (U0[tu] * VA[ti]).sum(1).numpy(); sB = (U0[tu] * VB[ti]).sum(1).numpy()
        uA = (UA[tu] * V0[ti]).sum(1).numpy(); uB = (UB[tu] * V0[ti]).sum(1).numpy()
        print(f"  {name:20s} val within: V_A {within_auc(sA, y):.4f} V_B {within_auc(sB, y):.4f} | U_A {within_auc(uA, y):.4f} U_B {within_auc(uB, y):.4f}", flush=True)
        say(f"{name} done")
