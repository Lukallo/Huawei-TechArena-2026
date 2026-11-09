#!/usr/bin/env python3
"""box4 R71: per-event HISTORY COMPOSITION columns (R68's top twin-vs-real feature) on box1's K24 lineage rows, appended to box4's
G6 extra block so box4_famw.py / box3_famx.py take them as one FEXTRA file. Block d uses cutoff c_d = T0 + d days (test: C4 / C7):
item vectors = R25 (_r25gb1 at c, unit), item clicks = train clicks with e_ts < c. History = the scored event's own history
(h_item, before the event by construction).
  h_coh       mean pairwise cos of the history items (nan if < 2)
  h_pop_sd    std of log1p(item clicks < c) over the history items (nan if < 2)
  c_clu_gap   cos(candidate, main cluster of the history) - cos(candidate, history centroid); main cluster = the larger of a
              batched 2-means (5 Lloyd steps on the sphere, init = medoid and the item least similar to it); nan if < 3 items
Output box/work/box4/box4_g6r71_{mode}.npz = G6 (box/work/box4_g6x_{mode}.npz) + these 3, same Rtr / Rte (asserted), mode, names.
  MODE=val python box/box4_r71_histcomp.py
"""
import os
import time

import numpy as np

t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)
MODE = os.environ.get("MODE", "val"); DIR = "box/work/k24"; VD = "box/work/k24r25"; NI = 50000
T0, DAY = 1737331200, 86400; NTR, TEST_DAY = (3, 4) if MODE == "val" else (6, 7); HM = 20
pre_ = "v_" if MODE == "val" else "final_"
Rtr = np.load(f"{DIR}/{pre_}Rtr.npy").astype(np.int64); Rte = np.load(f"{DIR}/{'v_Rva' if MODE == 'val' else 'final_Rev'}.npy").astype(np.int64)
G = np.load(f"box/work/box4_g6x_{MODE}.npz"); assert np.array_equal(G["Rtr"], Rtr) and np.array_equal(G["Rte"], Rte)
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
r_ts = T["e_ts"][T["r_ev"]]; ets = r_ts[Rtr]; blk = np.zeros(len(Rtr), int)
for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
    blk[s:] = b + 1
assert np.unique(blk).tolist() == list(range(1, NTR + 1))
r_item, r_click = T["r_item"].astype(np.int64), T["r_click"].astype(bool)


def cols(cut, Z, R):
    assert Z["e_ts"][Z["r_ev"][R]].min() >= cut
    V = unit(np.load(f"{VD}/sphfit_c{cut}_k24_r25gb1.npy").astype(np.float64))
    m = (r_ts < cut) & r_click; lc = np.log1p(np.bincount(r_item[m], minlength=NI).astype(float))
    ev = Z["r_ev"][R]; evs, inv = np.unique(ev, return_inverse=True); ho = Z["h_off"]
    n = np.minimum(ho[evs + 1] - ho[evs], HM); H = np.full((len(evs), HM), -1, np.int64)
    for k in range(HM):  # last HM history items of each event (most recent), padded with -1
        ok = n > k; H[ok, k] = Z["h_item"][ho[evs[ok] + 1] - n[ok] + k]
    msk = H >= 0; X = V[np.maximum(H, 0)] * msk[..., None]                      # (E, HM, 8)
    S = X.sum(1); nn = msk.sum(1).astype(float)
    coh = np.where(nn >= 2, ((S ** 2).sum(1) - nn) / np.maximum(nn * (nn - 1), 1), np.nan)
    pl = np.where(msk, lc[np.maximum(H, 0)], np.nan); psd = np.where(nn >= 2, np.nanstd(np.where(msk, pl, np.nan), 1), np.nan)
    # batched spherical 2-means
    Gm = np.einsum('ekd,ejd->ekj', X, X); Gm[~msk] = -9; Gm.transpose(0, 2, 1)[~msk] = -9
    med = np.where(msk, np.where(msk[:, None, :], Gm, 0).sum(2), -1e9).argmax(1)
    far = np.where(msk, Gm[np.arange(len(evs)), med], 9).argmin(1)
    Cc = np.stack([X[np.arange(len(evs)), med], X[np.arange(len(evs)), far]], 1)   # (E, 2, 8)
    for _ in range(5):
        a = np.einsum('ekd,ecd->ekc', X, Cc).argmax(2)
        Cc = unit(np.stack([((a == c) & msk)[..., None] * X for c in (0, 1)], 1).sum(2))
    a = np.einsum('ekd,ecd->ekc', X, Cc).argmax(2); sz = np.stack([((a == c) & msk).sum(1) for c in (0, 1)], 1)
    main = Cc[np.arange(len(evs)), sz.argmax(1)]; cen = unit(S)
    vj = V[Z["r_item"][R].astype(np.int64)]
    gap = (vj * main[inv]).sum(1) - (vj * cen[inv]).sum(1); gap[nn[inv] < 3] = np.nan
    F = np.column_stack([coh[inv], psd[inv], gap]).astype(np.float32)
    log(f"  cut {cut}: rows {len(R):,}, events {len(evs):,}; h_coh mean {np.nanmean(F[:, 0]):.4f}, pop_sd {np.nanmean(F[:, 1]):.3f}, "
        f"gap mean {np.nanmean(F[:, 2]):+.4f} sd {np.nanstd(F[:, 2]):.4f}; nan share {np.isnan(F).mean(0).round(3)}")
    return F


Ftr = np.zeros((len(Rtr), 3), np.float32)
for d in range(1, NTR + 1):
    m = np.flatnonzero(blk == d); Ftr[m] = cols(T0 + d * DAY, T, Rtr[m])
Ate = cols(T0 + TEST_DAY * DAY, T if MODE == "val" else E, Rte)
names = [str(x) for x in G["names"]] + ["h_coh", "h_pop_sd", "c_clu_gap"]
np.savez(f"box/work/box4/box4_g6r71_{MODE}.npz", Ftr=np.hstack([G["Ftr"], Ftr]).astype(np.float32), Ate=np.hstack([G["Ate"], Ate]).astype(np.float32),
         names=np.array(names), Rtr=Rtr, Rte=Rte, mode=MODE)
log(f"R71_OK {MODE}: G6 {G['Ftr'].shape[1]} + 3 -> box/work/box4/box4_g6r71_{MODE}.npz")
