#!/usr/bin/env python3
"""F1 follow-up: within-event-centered residuals of the history-augmented exposure features (fm_f1_histexpo.py).
The spec'd GBDT residual (ex_nimp + diffs, uncentered) loses even with the OLD columns (-0.00026), i.e. it re-orders
events. Here the residual only moves rows inside their event: probit(rank(blend)) + g * zc, zc = feature centered
within event and scaled to unit sd, g cross-fit on event halves (fm_gate layout: 2 repeats x 2 halves, seed 0).
Also a regularised GBDT on centered columns only. Re-runs the feature part of fm_f1_histexpo.py (exec of its top).
Writes data/fm_f1_lin_va.npy (OOF of the best linear variant). ~1.4 GB.
"""
import numpy as np
src = open("fm_f1_histexpo.py").read()
exec(src[:src.index("# (i) standalone AUCs by cohort")])

off = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6))
rng = np.random.default_rng(0); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
G = np.r_[-0.5:0.501:0.01]


def cen(v):
    v = v.reshape(E, 10).astype(np.float64); v = (v - v.mean(1, keepdims=True)).ravel()
    return v / (v.std() + 1e-12)


def gate(zz, tag):
    d, gs, oof = [], [], np.zeros(n)
    for tr in halves:
        te = ~tr
        g = max(G, key=lambda g: AUC(y[tr], off[tr] + g * zz[tr]))
        d.append(AUC(y[te], off[te] + g * zz[te]) - AUC(y[te], off[te])); gs.append(round(float(g), 2))
        oof[te] += (off[te] + g * zz[te]) / 2
    d = np.array(d)
    print(f"  {tag:40s} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) g {gs}", flush=True)
    return d, oof


print("linear centered residual, probit(blend) + g*zc:")
res = {}
for c in ("ex_cos", "ex1_17"):
    res[f"A {c} diff"] = gate(cen(FA[c] - Fo[c]), f"A {c} new-minus-old")
    res[f"B {c} diff"] = gate(cen(FB[c] - Fo[c]), f"B {c} new-minus-old")
    res[f"A {c} new"] = gate(cen(FA[c]), f"A {c} new (level)")
    res[f"old {c}"] = gate(cen(Fo[c]), f"control old {c} (level)")
res["noise"] = gate(cen(rng.normal(size=n)), "control noise")
# cohort-restricted: only users with few impressions (where the extras matter)
few = (Fo["ex_nimp"] <= np.log1p(30))
for c in ("ex_cos", "ex1_17"):
    res[f"A {c} diff few"] = gate(cen(FA[c] - Fo[c]) * few, f"A {c} diff, u_imp<=30 only")
    res[f"B {c} diff few"] = gate(cen(FB[c] - Fo[c]) * few, f"B {c} diff, u_imp<=30 only")

print("regularised GBDT on centered columns only (no nimp), 4 user folds:")
P2 = dict(objective="binary", num_leaves=15, learning_rate=0.02, min_data_in_leaf=2000, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=NT, seed=0)
fold = np.repeat(np.random.default_rng(0).integers(0, 4, E), 10)
for tag, F in (("A", FA), ("B", FB)):
    X = np.column_stack([cen(F[c] - Fo[c]) for c in COLS] + [cen(F[c]) for c in COLS[:2]])
    d = []
    for f in range(4):
        tr, te = fold != f, fold == f
        mdl = lgb.train(P2, lgb.Dataset(X[tr], y[tr], init_score=off[tr]), 150)
        d.append(AUC(y[te], off[te] + mdl.predict(X[te], raw_score=True)) - AUC(y[te], off[te]))
    d = np.array(d); print(f"  {tag} centered GBDT {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0)", flush=True)

best = max((k for k in res if k != "noise" and not k.startswith("old")), key=lambda k: res[k][0].mean())
print(f"best linear: {best} {res[best][0].mean():+.6f}")
np.save("data/fm_f1_lin_va.npy", res[best][1])
print("cohort breakdown, best linear OOF vs blend:")
for line in cohort_table(y, {"blend": blend, "lin": res[best][1]}, coh):
    print("   ", line)
say("wrote data/fm_f1_lin_va.npy")
