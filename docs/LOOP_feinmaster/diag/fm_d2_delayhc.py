#!/usr/bin/env python3
"""fm-discoverer D2b (1 Nov night): has-click from (delay, h_len, u_imp) - the selection channel. fm_d2_cohscale.out (A)
showed the has-click rate rising with delay CONDITIONAL on h_len (h20 0.652 -> 0.706, h10-19 0.596 -> 0.666 from 0 to
72 h) while the marginal is flat (Q43). Mechanism: the delay to the user's first post-cutoff event and u_imp measure
the event rate lambda_u; given the click count (h_len, train clicks), a low lambda_u means a high click-per-event
propensity c_u. Eval delays run to 168 h, so this channel is pushed further on eval than val can show.

Part 1 (pool, VAL_DAY=4): event-level logistic has-click model on [log-sum-exp of the probit blend, delay, h_len,
  u_imp, user rates, history-timestamp age], cross-fit by 4 event folds; its non-blend part is added as a probit
  offset with g chosen on the train folds. Held-out global delta vs the blend. Variants isolate the delay x h_len
  interaction and a noise control.
Part 2 (far split, train labels only): cutoff C1 = T0 + 1 d; targets = each user's first event >= C1 (delays to 144 h).
  has-click rate by delay bin x h_len bin to 144 h; a logistic fitted on delays <= 72 h evaluated on 72-144 h
  (calibration and has-click AUC), with delay as log(delay) vs clipped at 72 h: does the pattern extrapolate?
< 1 GB, ~3 min.
"""
import sys, time
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + ""))
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score as AUC
from sklearn.linear_model import LogisticRegression
from fm_cohorts import load_pool, val_cohorts, within_auc, cohort_vars, T0, DAY

t0 = time.time()
_z = np.load((_FMR + "/data/train.npz"))
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_ts")}
y, ri, blend, rg = load_pool(); n = len(y); E = n // 10
C4 = T0 + 4 * DAY
coh, cv = val_cohorts(T, ri)
base = AUC(y, blend)
pb = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6)); PB = pb.reshape(E, 10)
Y = y.reshape(E, 10); hc = Y.sum(1)
ev_idx = T["r_ev"][ri].reshape(E, 10)[:, 0]; ev_user = T["e_user"][ev_idx]
rng = np.random.default_rng(0); fold = rng.integers(0, 4, E)
hl_e = cv["hl"].reshape(E, 10)[:, 0]; dh_e = cv["dh"].reshape(E, 10)[:, 0]; ui_e = cv["uimp"].reshape(E, 10)[:, 0]
hbin = lambda h: np.searchsorted([1, 5, 10, 20], h, side="right")
NU = int(T["e_user"].max()) + 1
ets = T["e_ts"]; pre = ets < C4
ev_click = np.bincount(T["r_ev"], weights=T["r_click"], minlength=len(ets)) > 0
u_ev = np.bincount(T["e_user"][pre], minlength=NU); u_hc = np.bincount(T["e_user"][pre], weights=ev_click[pre], minlength=NU)
p0 = u_hc.sum() / u_ev.sum()


def event_feats(ev_idx, hl, dh, uimp, u_ev, u_hc, cut, clip=None):
    """label-free except the user's pre-cutoff has-click rate (labels < cut). Returns (X, names)."""
    d = np.minimum(dh, clip) if clip else dh
    ue = u_ev[T["e_user"][ev_idx]]; uh = u_hc[T["e_user"][ev_idx]]
    urate = (uh + 20 * p0) / (ue + 20)
    # history-timestamp age: hours from the oldest history click to the cutoff (0 if empty)
    h0 = T["h_off"][ev_idx]; h1 = T["h_off"][ev_idx + 1]
    oldest = np.array([T["h_ts"][a] if b > a else cut for a, b in zip(h0, h1)])
    age_h = np.maximum((cut - oldest) / 3600.0, 1.0)
    H = np.eye(5)[hbin(hl)]
    cols = {"log_delay": np.log(np.maximum(d, 0.5)), "log1p_uimp": np.log1p(uimp), "log_urate": np.log(urate / (1 - urate)),
            "has_uimp": (uimp > 0).astype(float), "log_age": np.log(age_h), "log_hl_per_age": np.log1p(hl) - np.log(age_h)}
    X = [H] + [c[:, None] for c in cols.values()]
    # interactions: log delay x h_len bins, log delay x log1p uimp
    X.append(H * np.log(np.maximum(d, 0.5))[:, None]); X.append((np.log(np.maximum(d, 0.5)) * np.log1p(uimp))[:, None])
    names = [f"h{k}" for k in range(5)] + list(cols) + [f"h{k}xlogd" for k in range(5)] + ["logd_x_uimp"]
    return np.hstack(X), names


lse = np.log(np.exp(PB).sum(1))
print(f"blend global {base:.5f}; event has-click AUC of blend lse {AUC(hc, lse):.5f} [{time.time()-t0:.0f}s]")


def resid_gate(X, name, grid=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5)):
    """logistic hc ~ lse + X on train folds; z = X.beta (event offset); g picked on train folds; held-out delta."""
    deltas, hcs, picks = [], [], []
    for f in range(4):
        tr = fold != f; te = fold == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xs = (X - mu) / sd
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(np.hstack([lse[tr, None], Xs[tr]]), hc[tr])
        z = Xs @ lr.coef_[0, 1:]
        best, bg = -1, 0.0
        for g in grid:
            s = (PB + (g * z)[:, None]).ravel(); m = np.repeat(tr, 10)
            a = AUC(y[m], s[m])
            if a > best + 1e-9:
                best, bg = a, g
        s = (PB + (bg * z)[:, None]).ravel(); m = np.repeat(te, 10)
        deltas.append(AUC(y[m], s[m]) - AUC(y[m], blend[m])); picks.append(bg)
        hcs.append(AUC(hc[te], lse[te] + lr.coef_[0, 1:] @ Xs[te].T / lr.coef_[0, 0]) - AUC(hc[te], lse[te]))
    d = np.array(deltas)
    print(f"  {name:34s} held-out {d.mean():+.5f} folds {np.round(d, 5).tolist()} ({(d > 0).sum()}/4 > 0) g {picks}; "
          f"event has-click AUC gain {np.mean(hcs):+.5f}")
    return d.mean()


X, names = event_feats(ev_idx, hl_e, dh_e, ui_e, u_ev, u_hc, C4)
print("\nPart 1: event-level residuals over the probit blend (pool, 4 event folds)")
print("  has-click rate by h_len bin x delay bin (val):")
for k in range(5):
    print(f"    h{k}: " + " ".join(f"{a}-{b}h {hc[(hbin(hl_e)==k)&(dh_e>=a)&(dh_e<b)].mean():.3f}" for a, b in [(0, 12), (12, 24), (24, 48), (48, 72)]))
print("  blend lse mean by h_len bin x delay bin (does the blend track it?):")
for k in range(5):
    print(f"    h{k}: " + " ".join(f"{a}-{b}h {lse[(hbin(hl_e)==k)&(dh_e>=a)&(dh_e<b)].mean():.3f}" for a, b in [(0, 12), (12, 24), (24, 48), (48, 72)]))
sel = lambda ks: X[:, [names.index(k) for k in ks]]
resid_gate(sel([f"h{k}" for k in range(5)]), "h_len bins only")
resid_gate(sel([f"h{k}" for k in range(5)] + ["log_delay"]), "h_len + log delay")
resid_gate(sel([f"h{k}" for k in range(5)] + ["log_delay"] + [f"h{k}xlogd" for k in range(5)]), "h_len x log delay")
resid_gate(sel([f"h{k}" for k in range(5)] + ["log_delay", "log1p_uimp", "has_uimp", "logd_x_uimp"]), "h_len + delay + uimp")
resid_gate(sel([f"h{k}" for k in range(5)] + ["log_urate", "log1p_uimp", "has_uimp"]), "h_len + user rate + uimp")
resid_gate(X, "all (incl. age, interactions)")
resid_gate(sel(["log_age", "log_hl_per_age"]), "history age only")
resid_gate(rng.standard_normal((E, 6)), "noise control (6 cols)")
# cohort view of the full model, in-sample fit on all for the breakdown of where the offset moves things
print(f"[{time.time()-t0:.0f}s]")

# ---------------- Part 2: far split (cutoff day 1), train labels only
print("\nPart 2: far split, cutoff C1 = T0 + 1 d, targets = each user's first event >= C1 (delays to 144 h)")
C1 = T0 + 1 * DAY
order = np.lexsort((ets, T["e_user"])); eu_s = T["e_user"][order]; first = np.ones(len(order), bool)
post = ets[order] >= C1
# first post-C1 event per user: among post events, the first per user in time order
seen = np.zeros(NU, bool); tgt = []
for i in np.where(post)[0]:
    u = eu_s[i]
    if not seen[u]:
        seen[u] = True; tgt.append(order[i])
tgt = np.array(tgt)
hl_f = (T["h_off"][tgt + 1] - T["h_off"][tgt]); dh_f = (ets[tgt] - C1) / 3600.0
pre1 = ets < C1
imp_u = np.bincount(T["e_user"][pre1], minlength=NU) * 10
ui_f = imp_u[T["e_user"][tgt]]
u_ev1 = np.bincount(T["e_user"][pre1], minlength=NU); u_hc1 = np.bincount(T["e_user"][pre1], weights=ev_click[pre1], minlength=NU)
hc_f = ev_click[tgt].astype(int)
print(f"  target events {len(tgt)}, delay {dh_f.min():.1f}-{dh_f.max():.1f} h, has-click {hc_f.mean():.4f}")
DBF = [(0, 12), (12, 24), (24, 48), (48, 72), (72, 96), (96, 120), (120, 144)]
print("  has-click rate (events) by h_len bin x delay bin, far split:")
for k in range(5):
    print(f"    h{k}: " + " ".join(f"{a}-{b}h {hc_f[(hbin(hl_f)==k)&(dh_f>=a)&(dh_f<b)].mean():.3f}({((hbin(hl_f)==k)&(dh_f>=a)&(dh_f<b)).sum()})" for a, b in DBF))
print("  mean u_imp by delay bin, far split: " + " ".join(f"{a}-{b}:{ui_f[(dh_f>=a)&(dh_f<b)].mean():.1f}" for a, b in DBF))
print("  share u_imp=0 by delay bin, far split: " + " ".join(f"{a}-{b}:{(ui_f[(dh_f>=a)&(dh_f<b)]==0).mean():.2f}" for a, b in DBF))
Xf, _ = event_feats(tgt, hl_f, dh_f, ui_f, u_ev1, u_hc1, C1)
Xf_clip, _ = event_feats(tgt, hl_f, dh_f, ui_f, u_ev1, u_hc1, C1, clip=72.0)
near = dh_f < 72; far = dh_f >= 72
for nm, XX in (("log delay (extrapolated)", Xf), ("delay clipped at 72 h", Xf_clip)):
    for fs, fn in (([f"h{k}" for k in range(5)] + ["log_delay"], "h_len + log delay"),
                   ([f"h{k}" for k in range(5)] + ["log_delay", "log1p_uimp", "has_uimp", "logd_x_uimp", "log_urate"], "h_len + delay + uimp + urate"),
                   (names, "all")):
        Z = XX[:, [names.index(k) for k in fs]]
        mu, sd = Z[near].mean(0), Z[near].std(0) + 1e-9; Zs = (Z - mu) / sd
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(Zs[near], hc_f[near])
        p = lr.predict_proba(Zs)[:, 1]
        print(f"  {nm:26s} {fn:30s} fit on < 72 h: AUC near {AUC(hc_f[near], p[near]):.4f} | far (72-144 h, n={far.sum()}) AUC "
              f"{AUC(hc_f[far], p[far]):.4f}, mean pred {p[far].mean():.4f} vs actual {hc_f[far].mean():.4f}; "
              + " ".join(f"{a}-{b}h pred {p[(dh_f>=a)&(dh_f<b)].mean():.3f}/act {hc_f[(dh_f>=a)&(dh_f<b)].mean():.3f}" for a, b in DBF[3:]))
# baseline: no delay at all
Z = Xf[:, [names.index(k) for k in [f"h{k}" for k in range(5)] + ["log1p_uimp", "has_uimp", "log_urate"]]]
mu, sd = Z[near].mean(0), Z[near].std(0) + 1e-9; Zs = (Z - mu) / sd
lr = LogisticRegression(C=1.0, max_iter=2000).fit(Zs[near], hc_f[near]); p = lr.predict_proba(Zs)[:, 1]
print(f"  no delay feature             h_len + uimp + urate           fit on < 72 h: AUC near {AUC(hc_f[near], p[near]):.4f} | far AUC {AUC(hc_f[far], p[far]):.4f}, "
      f"mean pred {p[far].mean():.4f} vs actual {hc_f[far].mean():.4f}")
print(f"done [{time.time()-t0:.0f}s]")
