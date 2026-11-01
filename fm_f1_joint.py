#!/usr/bin/env python3
"""F1 incremental test: is the history-exposure DIFF additive to the old exposure level as a within-event residual?
probit(rank(blend)) + g1*cen(old) + g2*cen(new - old), (g1, g2) on a grid fitted on event halves (fm_gate layout),
vs the g1-only model. Variants A/B x {ex_cos, ex1_17}. Writes data/fm_f1_joint_va.npy (best joint OOF) and
data/fm_f1_oldlvl_va.npy (old-level-only OOF, the control). Re-runs the feature part of fm_f1_histexpo.py. ~1.4 GB.
"""
import numpy as np
src = open("fm_f1_histexpo.py").read()
exec(src[:src.index("# (i) standalone AUCs by cohort")])
off = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6))
rng = np.random.default_rng(0); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
cen = lambda v: (lambda w: (w / (w.std() + 1e-12)))((v.reshape(E, 10) - v.reshape(E, 10).mean(1, keepdims=True)).ravel().astype(np.float64))
G1 = np.r_[0:0.0601:0.005]; G2 = np.r_[-0.02:0.0601:0.005]


def fit(z1, z2, joint, tag):
    d, gs, oof = [], [], np.zeros(n)
    for tr in halves:
        te = ~tr
        cand = [(a, b) for a in G1 for b in (G2 if joint else [0.0])]
        a, b = max(cand, key=lambda g: AUC(y[tr], off[tr] + g[0] * z1[tr] + g[1] * z2[tr]))
        s = off[te] + a * z1[te] + b * z2[te]
        d.append(AUC(y[te], s) - AUC(y[te], off[te])); gs.append((round(a, 3), round(b, 3))); oof[te] += s / 2
    d = np.array(d); print(f"  {tag:34s} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) g {gs}", flush=True)
    return d, oof


out = {}
for c in ("ex_cos", "ex1_17"):
    z1 = cen(Fo[c]); d0, o0 = fit(z1, z1 * 0, False, f"old {c} level only")
    out[f"old {c}"] = (d0, o0)
    for tag, F in (("A", FA), ("B", FB)):
        d, o = fit(z1, cen(F[c] - Fo[c]), True, f"old {c} + {tag} diff")
        print(f"    increment over old-level-only: {d.mean() - d0.mean():+.6f} folds {np.round(d - d0, 5)} ({(d - d0 > 0).sum()}/4 > 0)")
        out[f"{tag} {c}"] = (d, o, d - d0)
best = max((k for k in out if not k.startswith("old")), key=lambda k: out[k][2].mean())
cbest = best.split()[1]
print(f"best increment: {best} {out[best][2].mean():+.6f} ({(out[best][2] > 0).sum()}/4)")
np.save("data/fm_f1_joint_va.npy", out[best][1]); np.save("data/fm_f1_oldlvl_va.npy", out[f"old {cbest}"][1])
print("cohort breakdown (blend / old-level-only / old + diff):")
for line in cohort_table(y, {"blend": blend, "oldlvl": out[f"old {cbest}"][1], "joint": out[best][1]}, coh):
    print("   ", line)
say("wrote data/fm_f1_joint_va.npy, data/fm_f1_oldlvl_va.npy")
