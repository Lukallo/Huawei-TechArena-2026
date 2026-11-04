#!/usr/bin/env python3
"""Paired SWAP select/confirm (Marsellus 01:37 rule). Base = REF - G0 * OLD (REF = shipped P5 val side, OLD = the shipped column at G0).
Per house half (wolf_screen splits): g fitted on the train half for NEW, delta = AUC_test(base + g NEW) - AUC_test(REF).
Select on halves {0,1} (rep 0), confirm on {2,3} (rep 1); bootstrap of the confirm-side delta over 1000 event resamples of the
confirm TEST halves (g from the corresponding train half).  python wolf_swapsel.py OLD.npy G0 NEW1.npy NEW2.npy ...
"""
import os, sys, numpy as np
sys.argv, args = sys.argv[:1], sys.argv[1:]
import importlib.util
spec = importlib.util.spec_from_file_location('S', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wolf_screen.py')); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
old = np.load(args[0]).astype(np.float64); G0 = float(args[1]); REF = S.base; B0 = REF - G0 * old; y = S.y; N, E = S.N, S.E
GR = np.round(np.arange(0, 0.141, 0.005), 3)
for p in args[2:]:
    z = np.load(p).astype(np.float64); z = (z - z.mean()) / z.std(); d, gs, bs = [], [], []
    for h, tr in enumerate(S.splits):
        te = ~tr; g = max(GR, key=lambda g: S.sub_auc(B0 + g * z, tr)); gs.append(g); s = B0 + g * z
        d.append(S.sub_auc(s, te) - S.sub_auc(REF, te))
        if h >= 2:   # confirm halves: bootstrap over events of this test half
            ev = np.flatnonzero(te[::10]); rb = np.random.default_rng(h); o1 = np.argsort(s, kind='stable'); o0 = np.argsort(REF, kind='stable'); vals = []
            for _ in range(500):
                c = np.zeros(E); np.add.at(c, rb.choice(ev, len(ev)), 1); w = np.repeat(c, 10)
                vals.append(S.wauc(s, w, o1) - S.wauc(REF, w, o0))
            bs.append(np.array(vals))
    d = np.array(d) * 1e5; bc = (bs[0] + bs[1]) / 2
    print(f'{os.path.basename(p)}: select {d[:2].mean():+.2f} [{d[0]:+.1f} {d[1]:+.1f}] | confirm {d[2:].mean():+.2f} [{d[2]:+.1f} {d[3]:+.1f}] e-5, '
          f'confirm boot P {np.mean(bc > 0):.3f} p10 {np.percentile(bc, 10) * 1e5:+.2f}e-5 | g {gs}', flush=True)
