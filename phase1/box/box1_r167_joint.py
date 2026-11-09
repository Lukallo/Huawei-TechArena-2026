"""fm-builder A2: joint MAP (users AND items on the unit ball of R^8, exact MNL + constant outside option c, slate-less
warm-up clicks as b u.v), copy of docs/LOOP_feinmaster/diag/fm_b2_joint.py with an eval mode.
Usage: python fm_a2_joint.py BETA OUTER [va|ev]
  va: events ts < C4, warm-up = train histories h_ts < T0 (identical to fm_b2_joint.py; writes the same U/V caches).
  ev: cutoff C7 = T0 + 7 d -> all train events (slates + clicks) in the MNL; warm-up = train histories h_ts < T0 PLUS eval.npz
      histories with h_ts strictly before that eval event's e_ts, keyed (user, item, minute), deduped against the train warm-up
      keys and against labelled train clicks (r_click = 1, keyed at the event minute). Writes data/fm_joint_b{BETA}_ev.npy =
      cos(U_u, V_i) for eval.npz rows in eval.npz row order (users with no event/click: U = 0 -> score 0).
Start V: sphfit data/sphfit_c1737676800_k24_lw.npy (fitted at C4; no C7 sphfit cache exists) in both modes.
Leak-free: fit uses only train labels/impressions (all < C7 <= every eval event) and history clicks strictly before each
eval event (given at prediction time); eval slates and eval labels never enter the fit.
"""
import sys, time
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.dirname(_os.path.abspath(__file__))
import numpy as np, torch
torch.set_num_threads(8)
t00 = time.time(); say = lambda *x: print(f"[{time.time() - t00:5.0f}s]", *x, flush=True)
T0, DAY = 1737331200, 86400
B = float(sys.argv[1]); OUTER = int(sys.argv[2]); MODE = sys.argv[3] if len(sys.argv) > 3 else "va"
assert MODE in ("va", "ev")
CUTO = _os.environ.get("CUT"); assert not (CUTO and MODE != "va")
CUT = int(CUTO) if CUTO else T0 + (4 if MODE == "va" else 7) * DAY; NU, NI = 54456, 50000
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in T.files}   # box1 R167: va-recipe joint at another cut (d6: C6), start V = sphfit at that cut
VFILE = f"{_FMR}/data/sphfit_c{CUTO or 1737676800}_k24_lw.npy"
V = torch.from_numpy(np.load(VFILE).astype(np.float32)); say("start V", VFILE)
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
assert (T["r_ev"][o].reshape(-1, 10) == np.arange(len(T["e_ts"]))[:, None]).all()
pe = np.flatnonzero(T["e_ts"] < CUT); say(f"mode {MODE}: events {len(pe)} of {len(T['e_ts'])}")
eu = torch.from_numpy(T["e_user"][pe].astype(np.int64)); Ce = torch.from_numpy(cand[pe].astype(np.int64))
Ye = torch.from_numpy(yev[pe].astype(np.float32)); Cf = Ce.reshape(-1)
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"])); m = T["h_ts"] < T0
k = np.unique(key(hu[m], T["h_item"][m], T["h_ts"][m]))
if MODE == "ev":
    E = np.load(f"{_FMR}/data/eval.npz")
    xu = np.repeat(E["e_user"].astype(np.int64), np.diff(E["h_off"])); xts = np.repeat(E["e_ts"], np.diff(E["h_off"]))
    mm = E["h_ts"] < xts; say(f"eval history clicks {len(mm)}, strictly before their event {mm.mean():.6f}")
    ke = np.unique(key(xu[mm], E["h_item"][mm], E["h_ts"][mm])); kts = (ke % (1 << 22)) * 60 + T0 - 30 * DAY
    c1 = T["r_click"] == 1; kl = np.unique(key(T["r_user"][c1], T["r_item"][c1], T["e_ts"][T["r_ev"][c1]]))
    mid = (kts >= T0) & (kts < CUT)
    say(f"eval hist keys {len(ke)}: pre-T0 {int((kts < T0).sum())} (in train warm-up {np.isin(ke[kts < T0], k).mean():.4f}), "
        f"[T0,C7) {int(mid.sum())} -> match to labelled train clicks {np.isin(ke[mid], kl).mean():.6f}, >= C7 {int((kts >= CUT).sum())}")
    add = np.setdiff1d(ke, np.union1d(k, kl)); say(f"warm-up keys: train {len(k)} + eval-new {len(add)}")
    k = np.union1d(k, add)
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
        z, lse, p = probs(Uc, Vc); r = (Ye - p)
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
V0 = V.clone()
for it in range(OUTER):
    U = step_block(U, V, "u"); say(f"outer {it} after U: loglik {ll(U, V):.0f}")
    V = step_block(U, V, "v"); say(f"outer {it} after V: loglik {ll(U, V):.0f}  |V| median {float(V.norm(dim=1).median()):.3f} cos(V,V0) mean {float((V * V0).sum(1).div(V.norm(dim=1)).mean()):.3f}")
sfx = (f"_cut{CUTO}" if CUTO else "") if MODE == "va" else "_ev"
np.save(f"{_FMR}/data/fm_b2_joint_b{B:g}{sfx}_V.npy", V.numpy()); np.save(f"{_FMR}/data/fm_b2_joint_b{B:g}{sfx}_U.npy", U.numpy())
if MODE == "ev":
    Un = (U / (U.norm(dim=1, keepdim=True) + 1e-9)).numpy(); Vn = (V / (V.norm(dim=1, keepdim=True) + 1e-9)).numpy()
    ru, rit = E["r_user"].astype(np.int64), E["r_item"].astype(np.int64)
    s = (Un[ru] * Vn[rit]).sum(1).astype(np.float64); assert len(s) == 529390 and np.isfinite(s).all()
    np.save(f"{_FMR}/data/fm_joint_b{B:g}_ev.npy", s)
    say(f"wrote data/fm_joint_b{B:g}_ev.npy: sd {s.std():.4f}, zero rows {int((s == 0).sum())}, "
        f"eval users with U=0 {int((np.linalg.norm(Un[np.unique(ru)], axis=1) < 1e-6).sum())} of {len(np.unique(ru))}")
