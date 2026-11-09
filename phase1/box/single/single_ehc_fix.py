#!/usr/bin/env python3
"""tyler 21:23 / oldboy 21:22 fix for SINGLE's ehc (replaces {PRE}*_ehc.npy from single_seggrp.py):
(1) beta-binomial prior (a, b) estimated ONCE per run at its latest TRAINING cut (v_: C3, d6_: C5, final_: C6; MoM on per-user event
    has-click rates of users with >= 1 event before that cut) and shared by every frame cut and the score cut of that run.
    Declared: frames earlier than that cut get a prior strength estimated from later labels (2 population scalars, accepted by tyler).
(2) asserts s > 0 and finite; (3) ehc = clip(logit((k_c + a) / (n_c + a + b)), -4, 4) with k_c / n_c from events < the row's own cut;
    users with no events < c -> 0."""
import hashlib, importlib.util
import numpy as np
O = "box/work/single"; md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()[:8]
spec = importlib.util.spec_from_file_location("sg", "box/single/single_seggrp.py"); sg = importlib.util.module_from_spec(spec); spec.loader.exec_module(sg)
T, ets, eu, hc, C, DAY, NU = sg.T, sg.ets, sg.eu, sg.hc_ev, sg.C, sg.DAY, sg.NU
def counts(c):
    pe = ets < c; return np.bincount(eu[pe], minlength=NU).astype(float), np.bincount(eu[pe], hc[pe], minlength=NU)
def prior(c):
    n, k = counts(c); r = k[n >= 1] / n[n >= 1]; m, v = r.mean(), r.var(); s = m * (1 - m) / v - 1
    assert s > 0, (c, s); return m * s, (1 - m) * s
def ehc(c, a, b):
    n, k = counts(c); p = (k + a) / (n + a + b); e = np.where(n >= 1, np.log(p / (1 - p)), 0.0); assert np.isfinite(e).all(); return np.clip(e, -4, 4).astype(np.float32)
for PRE, (VD, END, NC) in {"v_": (4, C(4), 3), "d6_": (6, C(6), 5), "final_": (7, C(7), 6)}.items():
    a, b = prior(C(NC)); E_ = {d: ehc(C(d), a, b) for d in range(1, NC + 2)}   # NC + 1 = the score cut
    Rtr = np.load(f"{O}/{PRE}Rtr.npy"); fc = []
    for d in range(1, NC + 1):
        rr = sg.rows_of(np.union1d(sg.first_events(C(d), END), np.where((ets >= C(d)) & (ets < C(d) + DAY))[0])); fc.append(np.full(len(rr), d))
    fc = np.concatenate(fc); assert len(fc) == len(Rtr)
    out = np.zeros(len(Rtr), np.float32)
    for d in range(1, NC + 1):
        m = fc == d; out[m] = E_[d][T["r_user"][Rtr[m]]]
    assert np.isfinite(out).all(); np.save(f"{O}/{PRE}tr_ehc.npy", out)
    if PRE == "final_":
        Ev = np.load("data/eval.npz"); R = np.load(f"{O}/final_Rev.npy"); x = E_[NC + 1][Ev["r_user"][R]]; tag = "ev"
    else:
        R = np.load(f"{O}/{PRE}Rva.npy"); x = E_[NC + 1][T["r_user"][R]]; tag = "va"
    assert np.isfinite(x).all(); np.save(f"{O}/{PRE}{tag}_ehc.npy", x)
    print(f"{PRE}: prior from cut C{NC}: a {a:.3f} b {b:.3f} | per-cut ehc sd (users w/ events) " +
          " ".join(f"C{d} {E_[d][E_[d] != 0].std():.3f}" for d in range(1, NC + 2)) +
          f" | tr_ehc {md5(f'{O}/{PRE}tr_ehc.npy')} {tag}_ehc {md5(f'{O}/{PRE}{tag}_ehc.npy')}", flush=True)
