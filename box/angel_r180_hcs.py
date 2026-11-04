#!/usr/bin/env python3
"""R180 Arm A 'R102-S' (angel, pre-registered 16:0x UTC 4 Nov): per-user has-click TRAIT adjusted for the slates the user saw.
Model over the user's events e' < cut:  hc_e' ~ Bern(sigmoid(alpha_u + beta * q_e')),  alpha_u ~ N(mu, tau^2)
  q_e' = slate mean of log1p(#clicks on the item in the 24 h strictly before e'), standardised with constants from events < C4.
  (beta, mu, tau^2) are fitted ONCE on events < C4 (Laplace-EM) and FIXED on every side; only the per-user evidence grows
  with the side's cut (R102's lesson: trait estimators sharpen on eval, nothing per-side standardised on the INPUT side).
  alpha_hat_u = Laplace posterior mean (Newton); column = alpha_hat_u on the scored event's 10 rows, standardised with the
  VAL column's mean / sd on every side (output std with val constants).
Leak-free: labels of events < cut only; q uses clicks strictly before the event's own time (its own click is excluded).
  MODE=val   rows = pool val rows (POOL va_rowidx order), cut C4         -> OUT (float32, one value per row)
  MODE=final rows = eval.npz rows (file order), cut C7                    -> OUT
  MODE=rows  ROWS=<npy of train row indices, 10 per event> CUT=<unix ts>  -> OUT in ROWS order (d6: box5_d6_rows, CUT C6)
Env: DATA_DIR (data), POOL (adx/pool_rg/pool_r6_rg.npz), OUT. Prints: fitted (beta, mu, tau), corr with the plain R102
beta-binomial probit on val (kill rule: > 0.97 -> dead), event has-click AUC of the raw column on val.
  MODE=val OUT=box/work/angel/r180_hcs_va.npy python box/angel_r180_hcs.py
"""
import os, sys, time
import numpy as np
from scipy.stats import norm

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
MODE = os.environ.get("MODE", "val"); D_ = os.environ.get("DATA_DIR", "data")
CUT = int(os.environ["CUT"]) if MODE == "rows" else (C4 if MODE == "val" else T0 + 7 * DAY)
T = np.load(f"{D_}/train.npz")
e_ts, e_user = T["e_ts"].astype(np.int64), T["e_user"].astype(np.int64); NE = len(e_ts); NU = int(e_user.max()) + 1
r_ev, r_item, r_click = T["r_ev"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"].astype(np.int64)
hc = np.bincount(r_ev, weights=r_click, minlength=NE); assert hc.max() <= 1, "more than one click per event"; hc = (hc > 0).astype(float)
say(f"train: {NE:,} events, {len(r_ev):,} rows, {NU:,} users; event has-click rate {hc.mean():.4f}")

# ---- q_e: slate mean of log1p(item clicks in [t - 24h, t)), every train event (its own click is at t, so excluded) ----
ck = np.flatnonzero(r_click == 1); ckey = np.sort(r_item[ck] * (1 << 36) + e_ts[r_ev[ck]])          # (item, ts) composite, sorted
rt = e_ts[r_ev]; khi = r_item * (1 << 36) + rt; klo = khi - DAY
cnt = np.searchsorted(ckey, khi, "left") - np.searchsorted(ckey, klo, "left")
q_raw = np.bincount(r_ev, weights=np.log1p(cnt), minlength=NE) / np.bincount(r_ev, minlength=NE)
pre4 = e_ts < C4; Q_MU, Q_SD = q_raw[pre4].mean(), q_raw[pre4].std(); q = (q_raw - Q_MU) / Q_SD      # VAL constants everywhere
say(f"q: 24h-trailing slate popularity, constants from events < C4: mu {Q_MU:.4f} sd {Q_SD:.4f}; corr(q, hc) on < C4 {np.corrcoef(q[pre4], hc[pre4])[0, 1]:+.4f}")
del ckey, khi, klo, cnt, rt

sig = lambda x: 1.0 / (1.0 + np.exp(-x))
def laplace(ev, beta, mu, tau2, iters=25):
    """Posterior mode (Laplace mean) and variance of alpha_u given fixed (beta, mu, tau2), events ev (indices into e_*)."""
    u, y, x = e_user[ev], hc[ev], q[ev]; a = np.full(NU, mu)
    for _ in range(iters):
        p = sig(a[u] + beta * x); g = np.bincount(u, weights=y - p, minlength=NU) - (a - mu) / tau2
        h = np.bincount(u, weights=p * (1 - p), minlength=NU) + 1.0 / tau2; step = g / h
        a += np.clip(step, -2, 2)
        if np.abs(step).max() < 1e-6: break
    p = sig(a[u] + beta * x); v = 1.0 / (np.bincount(u, weights=p * (1 - p), minlength=NU) + 1.0 / tau2)
    return a, v

# ---- population parameters ONCE on events < C4 (Laplace-EM, alternating beta / (mu, tau2)) ----
ev4 = np.flatnonzero(pre4); u4, y4, x4 = e_user[ev4], hc[ev4], q[ev4]
n4 = np.bincount(u4, minlength=NU); k4 = np.bincount(u4, weights=y4, minlength=NU); ok = n4 >= 5; r = k4[ok] / n4[ok]
m_ = r.mean(); v_ = max(r.var() - np.mean(r * (1 - r) / n4[ok]), 1e-4)                               # R102's MoM excess variance
mu = float(np.log(m_ / (1 - m_))); tau2 = float(v_ / (m_ * (1 - m_)) ** 2); beta = 0.0
for it in range(8):
    a, v = laplace(ev4, beta, mu, tau2)
    for _ in range(10):                                                                               # beta: Newton, alpha fixed
        p = sig(a[u4] + beta * x4); gb = np.sum(x4 * (y4 - p)); hb = np.sum(x4 * x4 * p * (1 - p)); beta += gb / hb
        if abs(gb / hb) < 1e-7: break
    has = n4 > 0; mu_n = float(a[has].mean()); tau2_n = float(((a[has] - mu_n) ** 2 + v[has]).mean())  # EM for the random effect
    say(f"  EM {it}: beta {beta:+.4f} mu {mu_n:+.4f} tau {np.sqrt(tau2_n):.4f} (users with events {has.sum():,})")
    conv = abs(mu_n - mu) < 1e-4 and abs(tau2_n - tau2) < 1e-4; mu, tau2 = mu_n, tau2_n
    if conv: break
PARAMS = dict(beta=beta, mu=mu, tau=float(np.sqrt(tau2)), q_mu=float(Q_MU), q_sd=float(Q_SD))
say("FIXED population params (from events < C4, used on every side):", {k: round(v, 5) for k, v in PARAMS.items()})

# ---- plain R102 (beta-binomial has-click probit, TAU 0) on val, for the corr kill rule ----
s_ = m_ * (1 - m_) / v_ - 1; a_bb, b_bb = m_ * s_, (1 - m_) * s_
def r102_probit(ev_scored_users, cut):
    pre = e_ts < cut; n = np.bincount(e_user[pre], minlength=NU); k = np.bincount(e_user[pre], weights=hc[pre], minlength=NU)
    return norm.ppf((a_bb + k[ev_scored_users]) / (a_bb + b_bb + n[ev_scored_users]))

# ---- val side (always computed: its constants standardise every output) ----
POOL = np.load(os.environ.get("POOL", "adx/pool_rg/pool_r6_rg.npz")); vri = POOL["va_rowidx"].astype(np.int64)
vev = r_ev[vri][::10]; assert (r_ev[vri].reshape(-1, 10) == vev[:, None]).all(), "pool val rows are not 10-row event runs"
assert (e_ts[vev] >= C4).all(), "val events must be at or after C4"
a4, _ = laplace(np.flatnonzero(e_ts < C4), beta, mu, tau2); col_va = a4[e_user[vev]]; A_MU, A_SD = col_va.mean(), col_va.std()
z102 = r102_probit(e_user[vev], C4); yv = hc[vev]
from sklearn.metrics import roc_auc_score as AUC
say(f"VAL: {len(vev):,} events; raw alpha mean {A_MU:+.4f} sd {A_SD:.4f}; corr(alpha, R102 probit) {np.corrcoef(col_va, z102)[0, 1]:.4f} "
    f"(kill if > 0.97); event has-click AUC alpha {AUC(yv, col_va):.4f} vs R102 {AUC(yv, z102):.4f}; "
    f"residual (alpha | R102) AUC {AUC(yv, col_va - np.polyfit(z102, col_va, 1)[0] * z102):.4f}")

# ---- the requested side ----
if MODE == "val":
    col = np.repeat(col_va, 10)
elif MODE == "rows":
    RR = np.load(os.environ["ROWS"]).astype(np.int64).ravel(); sev = r_ev[RR]; assert (sev.reshape(-1, 10) == sev[::10, None]).all()
    assert (e_ts[sev] >= CUT).all(), "ROWS must be events at or after CUT"
    a_c, _ = laplace(np.flatnonzero(e_ts < CUT), beta, mu, tau2); col = a_c[e_user[sev]]
    say(f"ROWS: cut {CUT}, {len(sev) // 10:,} events; raw alpha mean {col.mean():+.4f} sd {col.std():.4f} (val {A_MU:+.4f} / {A_SD:.4f})")
else:
    E = np.load(f"{D_}/eval.npz"); eu, erv = E["e_user"].astype(np.int64), E["r_ev"].astype(np.int64)
    assert (np.bincount(erv, minlength=len(eu)) == 10).all(), "eval.npz: not 10 rows per event"   # any row order: col = alpha[user of row's event]
    a_c, _ = laplace(np.flatnonzero(e_ts < CUT), beta, mu, tau2); col = a_c[eu][erv]
    say(f"FINAL: cut {CUT}, {len(eu):,} eval events; raw alpha mean {col.mean():+.4f} sd {col.std():.4f} (val {A_MU:+.4f} / {A_SD:.4f})")
col = ((col - A_MU) / A_SD).astype(np.float32)
out = os.environ.get("OUT", f"box/work/angel/r180_hcs_{MODE}.npy"); os.makedirs(os.path.dirname(out) or ".", exist_ok=True); np.save(out, col)
say(f"{MODE}: {len(col):,} rows -> {out}; params {PARAMS}")
