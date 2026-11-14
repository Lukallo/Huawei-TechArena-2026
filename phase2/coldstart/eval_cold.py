"""#73 cold-start: item-only scores, time split (fit 6-7 Jan, eval 8 Jan). See PREREG.md."""
import sys, numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "data/round-1/phase-2-round-1-input/"
fb = pd.read_json(D + "feedback.jsonl", lines=True, convert_dates=False)
items = pd.Index(sorted({i for l in fb.displayed_items for i in l}))
fb["d"] = fb.displayed_items.map(lambda l: items.get_indexer(l))
fb["c"] = fb.clicked_item.map(lambda x: -1 if x is None or (isinstance(x, float) and np.isnan(x)) else items.get_loc(x))
cut = pd.Timestamp("2025-01-08").timestamp()
fit, ev = fb[fb.timestamp < cut], fb[fb.timestamp >= cut]
n = len(items)

def counts(df):
    imp = np.bincount(np.concatenate(df.d.values), minlength=n).astype(float)
    clk = np.bincount(df.c[df.c >= 0], minlength=n).astype(float)
    return imp, clk

def fit_logit(df, lam=1.0, iters=300, lr=0.5):
    S = df.d.values; k = np.array([len(s) for s in S]); rows = np.repeat(np.arange(len(S)), k)
    cols = np.concatenate(S); c = df.c.values
    b = np.zeros(n); b0 = 0.0
    for _ in range(iters):
        e = np.exp(b[cols]); den = np.exp(b0) + np.bincount(rows, e, minlength=len(S))
        p = e / den[rows]; p0 = np.exp(b0) / den
        g = -np.bincount(cols, p, minlength=n); g += np.bincount(c[c >= 0], minlength=n); g -= lam * b
        g0 = (c < 0).sum() - p0.sum()
        b += lr * g / np.maximum(np.bincount(cols, minlength=n), 1); b0 += lr * g0 / len(S)
    return b, b0

imp, clk = counts(fit); m = clk.sum() / imp.sum()
scores = {"P0_clicks": clk + 1e-6 * imp, "P1_ctr": (clk + 20 * m) / (imp + 20)}
b, b0 = fit_logit(fit); scores["P2_logit"] = b
rng = np.random.default_rng(0); scores["C_shuffled"] = rng.permutation(b)
print(f"fit slates {len(fit)}, eval slates {len(ev)}, items {n}, global ctr {m:.4f}, b0 {b0:.3f}")

# held-out per-event arrays for bootstrap
E = ev.reset_index(drop=True); k = E.d.map(len).values; er = np.repeat(np.arange(len(E)), k)
ec = np.concatenate(E.d.values); eclk = (ec == np.repeat(E.c.values, k)).astype(float)
N = 50
def topset(s):
    seen = np.zeros(n, bool); seen[ec] = True
    o = np.argsort(-s); o = o[seen[o]]; return o[:N]
B = 1000; W = rng.multinomial(len(E), np.ones(len(E)) / len(E), size=B)  # event bootstrap weights
res = {}
for name, s in scores.items():
    inT = np.isin(ec, topset(s)).astype(float)
    num = np.array([np.bincount(er, eclk * inT, minlength=len(E))]).ravel(); den = np.bincount(er, inT, minlength=len(E))
    Mb = (W @ num) / (W @ den); res[name] = Mb
    print(f"{name:11s} M(top{N}) = {num.sum()/den.sum():.4f}  (impr {int(den.sum())})  boot sd {Mb.std():.4f}")
for name in ["P1_ctr", "P2_logit", "C_shuffled"]:
    d = res[name] - res["P0_clicks"]; print(f"{name} - P0: {d.mean():+.4f} +- {d.std():.4f} (z {d.mean()/d.std():.1f})")
for name in ["P1_ctr", "P2_logit"]:
    d = res[name] - res["C_shuffled"]; print(f"{name} - C : {d.mean():+.4f} +- {d.std():.4f} (z {d.mean()/d.std():.1f})")
# within-slate pairwise AUC, clicked slates
cl = E.c.values >= 0; off = np.concatenate([[0], np.cumsum(k)])
for name, s in scores.items():
    w = t = 0.0
    for r in np.flatnonzero(cl):
        d = ec[off[r]:off[r+1]]; ci = E.c.values[r]
        for j in d:
            if j != ci: t += 1; w += 1.0 if s[ci] > s[j] else (0.5 if s[ci] == s[j] else 0.0)
    print(f"{name:11s} within-slate AUC {w/t:.4f}")
