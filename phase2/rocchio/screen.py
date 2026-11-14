"""#70 stage 1: does skip-aware (Rocchio) taste rank held-out slates better than click-only taste? See PREREG.md."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "offer"))
import offer
D = sys.argv[1] if len(sys.argv) > 1 else "data/round-1/phase-2-round-1-input/"
fb = pd.read_json(D + "feedback.jsonl", lines=True, convert_dates=False)
items = pd.Index(sorted({i for l in fb.displayed_items for i in l} | set(fb.clicked_item.dropna())))
users = pd.Index(sorted(fb.user_id.unique()))
fb["u"] = users.get_indexer(fb.user_id)
fb["d"] = fb.displayed_items.map(lambda l: items.get_indexer(l))
fb["c"] = [-1 if x is None or x != x else items.get_loc(x) for x in fb.clicked_item]
cut = pd.Timestamp("2025-01-08").timestamp()
fit, ev = fb[fb.timestamp < cut], fb[fb.timestamp >= cut]
nU, nI = len(users), len(items)
fc = fit[fit.c >= 0]
V = offer.item_vectors(fc.u.values, fc.c.values, nU, nI, dim=12)
d = V.shape[1]
Qc = np.zeros((nU, d)); np.add.at(Qc, fc.u.values, V[fc.c.values]); nclk = np.bincount(fc.u, minlength=nU)
ku = np.repeat(fit.u.values, fit.d.map(len).values); ki = np.concatenate(fit.d.values)
kc = np.repeat(fit.c.values, fit.d.map(len).values); sk = ki != kc
su, si = ku[sk], ki[sk]
def skipsum(su, si):
    S = np.zeros((nU, d)); np.add.at(S, su, V[si]); return S, np.bincount(su, minlength=nU)
S, ns = skipsum(su, si)
rng = np.random.default_rng(0)
perm = rng.permutation(nU); Sc, nsc = S[perm], ns[perm]           # someone else's skips
unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
mc = Qc / np.maximum(nclk, 1)[:, None]
T = {"q0": unit(Qc)}
for b in (0.4, 0.8, 1.2):
    T[f"qR{b}"] = unit(mc - b * S / (ns + 5)[:, None])
T["C0.8"] = unit(mc - 0.8 * Sc / (nsc + 5)[:, None])
E = ev[(ev.c >= 0)]
warm = nclk[E.u.values] > 0
print(f"items {nI} users {nU}; fit slates {len(fit)}, held-out clicked slates {len(E)} (warm {warm.sum()}, cold {(~warm).sum()})")
def per_user_auc(q, mask):
    w = np.zeros(nU); t = np.zeros(nU)
    for u, dd, c in zip(E.u.values[mask], E.d.values[mask], E.c.values[mask]):
        s = V[dd] @ q[u]; sc = V[c] @ q[u]
        for j, x in zip(dd, s):
            if j != c: t[u] += 1; w[u] += 1.0 if sc > x else (0.5 if sc == x else 0.0)
    return w, t
B = 1000
for label, mask in (("warm", warm), ("cold-with-skips", ~warm)):
    R = {k: per_user_auc(q, mask) for k, q in T.items()}
    us = np.flatnonzero(R["q0"][1] > 0)
    if len(us) == 0: continue
    W = rng.multinomial(len(us), np.ones(len(us)) / len(us), size=B)
    boot = {k: (W @ w[us]) / (W @ t[us]) for k, (w, t) in R.items()}
    print(f"-- {label}: {len(us)} users")
    for k, (w, t) in R.items(): print(f"   {k:6s} AUC {w[us].sum()/t[us].sum():.4f}")
    for k in ("qR0.4", "qR0.8", "qR1.2"):
        x = boot[k] - boot["q0"]; y = boot[k] - boot["C0.8"]
        print(f"   {k} - q0: {x.mean():+.4f} +- {x.std():.4f} (z {x.mean()/x.std():.1f}) | - C: {y.mean():+.4f} +- {y.std():.4f} (z {y.mean()/y.std():.1f})")
