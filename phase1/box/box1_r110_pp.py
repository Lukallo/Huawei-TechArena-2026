#!/usr/bin/env python3
"""box1 R110 offset prep: posterior-predictive taste per pool val row from a Langevin samples npz (U, V samples): pp_ts = mean_s u_s.v_s
(the R45 PP 'pp_ts' column), in pool va_rowidx order, std-ed.   python box/box1_r110_pp.py samples.npz out_va.npy"""
import sys, numpy as np
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]; T = np.load("data/train.npz")
u, i = T["r_user"][vri].astype(np.int64), T["r_item"][vri].astype(np.int64)
z = np.load(sys.argv[1]); Us, Vs = z["U"], z["V"]; acc = np.zeros(len(vri))
for k in range(len(Us)):
    acc += np.einsum("nd,nd->n", Us[k][u].astype(np.float32), Vs[k][i].astype(np.float32))
p = acc / len(Us); np.save(sys.argv[2], ((p - p.mean()) / p.std()).astype(np.float32)); print("saved", sys.argv[2], len(Us), "samples")
