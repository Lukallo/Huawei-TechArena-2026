#!/usr/bin/env python3
"""fm-discoverer round 4, D4c: the F6 far split applied to A1's information source.  Eval delays run to 168 h; VAL_DAY=4
stops at 72 h.  Does the exposure-profile signal (A1's ex_cos_old and its history-augmented B variant) decay with delay
beyond 72 h, i.e. is the profile built from impressions before the cutoff stale by the time of a far event?
Split: cutoff C = T0 + d days (d = 1, 2), base = train rows with event time < C, targets = each user's FIRST event >= C
(train labels, delays to 144 h / 120 h; same selection mechanism as val and eval).  Reported: within-event AUC of ex_cos
(old; B) by delay bin, at fixed u_imp bin (u_imp = 0: no base profile -> no staleness possible; u_imp > 0: the staleness
test) and fixed h_len bin; a taste baseline (pre-C click SVD cosine to the history mean) by the same bins for the relative
reading.  Label-free features; labels only to read AUCs.  ~1.5 GB, ~6 min.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from fm_d3_common import *                       # noqa
from r5b_expo import _unit, NU, NI

F32 = np.float32
_z = np.load(f"{ROOT}/data/train.npz")
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
r_ts = T["e_ts"][T["r_ev"]]; ho = T["h_off"]
cosf = lambda a, b: (a * b).sum(1) / (np.linalg.norm(a, axis=1) + 1e-9) / (np.linalg.norm(b, axis=1) + 1e-9)


def expo_svd(bu, bi, tu, ti, k=24):
    su = np.r_[bu, tu]; si = np.r_[bi, ti]
    key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
    _, s, Vt = svds(Mn.astype(np.float64), k=k, random_state=0)
    o = np.argsort(-s); return _unit(Vt[o].T * np.sqrt(s[o])).astype(F32)


def ex_cos(Fi, bu, bi, tu, ti, k=24):
    nb = np.bincount(bu, minlength=NU).astype(F32)
    Pb = np.zeros((NU, k), F32); np.add.at(Pb, bu, Fi[bi])
    fi = Fi[ti]; own = fi.reshape(-1, 10, k).sum(1)
    eu = (Pb[tu] + np.repeat(own, 10, 0)) / (nb[tu] + 10)[:, None]
    return (eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)


for d in (1, 2):
    C = T0 + d * DAY
    say(f"\n===== far split, cutoff C{d} = T0 + {d} d =====")
    ets = T["e_ts"]; order = np.lexsort((ets, T["e_user"]))
    post = ets[order] >= C
    # among post-cutoff events sorted by (user, ts), the first per user
    po = order[post]; pu = T["e_user"][po]
    tgt = po[np.r_[True, pu[1:] != pu[:-1]]]
    tgt = np.sort(tgt)
    blk = np.empty(len(ets), np.int64); blk[T["r_ev"][::10]] = np.arange(len(ets))   # rows of event e: blk[e]*10 .. +9
    rows = (blk[tgt][:, None] * 10 + np.arange(10)).ravel()
    assert (T["r_ev"][rows] == np.repeat(tgt, 10)).all()
    tu, ti = T["r_user"][rows].astype(np.int64), T["r_item"][rows].astype(np.int64)
    yy = T["r_click"][rows].astype(np.int8)
    dh = (ets[tgt] - C) / 3600.0; hl = (ho[tgt + 1] - ho[tgt])
    m = r_ts < C
    bu, bi = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64)
    ui = np.bincount(bu, minlength=NU)[T["e_user"][tgt]]
    print(f"targets {len(tgt):,} events, delays {dh.min():.1f}-{dh.max():.1f} h, has-click {np.mean(yy.reshape(-1, 10).sum(1) > 0):.4f}; base rows {m.sum():,}")
    hidx = np.concatenate([np.arange(ho[e], ho[e + 1]) for e in tgt]); hu = np.repeat(T["e_user"][tgt].astype(np.int64), ho[tgt + 1] - ho[tgt])
    hts = T["h_ts"][hidx]; hit = T["h_item"][hidx].astype(np.int64)
    print(f"history entries {len(hidx):,}: < T0 {(hts < T0).sum():,}; [T0, C) {((hts >= T0) & (hts < C)).sum():,}; >= C {(hts >= C).sum():,} (must be 0)")
    assert (hts < C).all()
    keep = hts < T0; xu, xi = hu[keep], hit[keep]
    Fi = expo_svd(bu, bi, tu, ti); cold = ex_cos(Fi, bu, bi, tu, ti); say("old")
    FiB = expo_svd(np.r_[bu, xu], np.r_[bi, xi], tu, ti); cB = ex_cos(FiB, np.r_[bu, xu], np.r_[bi, xi], tu, ti); say("B")
    # taste baseline: click SVD (pre-C clicks + warm-up history entries), cosine to the event's history mean
    cu, ci = bu[T["r_click"][m] == 1], bi[T["r_click"][m] == 1]
    key = np.unique(np.r_[cu, xu] * NI + np.r_[ci, xi]); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
    _, s, Vt = svds(Mn.astype(np.float64), k=9, random_state=0); o9 = np.argsort(-s)
    V = _unit(Vt[o9].T[:, 1:] * np.sqrt(s[o9][1:])).astype(F32); del M, Mn
    Et = len(tgt); hn = ho[tgt + 1] - ho[tgt]; eid = np.repeat(np.arange(Et), hn)
    hm = np.zeros((Et, 8), F32); np.add.at(hm, eid, V[hit]); taste = cosf(V[ti], np.repeat(hm, 10, 0)); say("taste")
    DBF = [(0, 12), (12, 24), (24, 48), (48, 72), (72, 96), (96, 120), (120, 144)]
    DBF = [(a, b) for a, b in DBF if a < dh.max()]
    bins = lambda mask: " ".join(f"{lo}-{hi}h:{within_auc(sc, yy, np.repeat(mask & (dh >= lo) & (dh < hi), 10)):.4f}" for lo, hi in DBF)
    cnts = lambda mask: " ".join(f"{lo}-{hi}h:{np.sum(mask & (dh >= lo) & (dh < hi) & (yy.reshape(-1, 10).sum(1) > 0))}" for lo, hi in DBF)
    for name, sc in (("ex_cos old", cold), ("ex_cos B (history-augmented)", cB), ("taste cos (click SVD)", taste)):
        print(f"\n{name}: within-event AUC by delay bin")
        print(f"  all           : {bins(np.ones(Et, bool))}")
        for a, b in ((0, 0), (1, 20), (21, 100), (101, 10 ** 7)):
            mk = (ui >= a) & (ui <= b)
            print(f"  u_imp {a:3d}-{b:<7d}: {bins(mk)}")
        for a, b in ((0, 0), (1, 4), (5, 19), (20, 20)):
            mk = (hl >= a) & (hl <= b)
            print(f"  h_len {a:2d}-{b:<2d}    : {bins(mk)}")
        if name == "ex_cos old":
            print(f"  click events  : {cnts(np.ones(Et, bool))}")
            print(f"  click ev u>0  : {cnts(ui > 0)}")
    # the staleness test proper: within AUC of ex_cos old at u_imp > 0, by base-evidence age = delay (profile fixed at C)
    # vs a profile that only uses the LAST 24 h of base impressions (does fresher base evidence hold up better at long delay?)
    bts = r_ts[m]; mrec = bts >= C - DAY
    crec = ex_cos(Fi, bu[mrec], bi[mrec], tu, ti)
    print()
    print(f"ex_cos (base = last 24 h before C only), within AUC by delay bin, u_imp > 0: {' '.join(f'{lo}-{hi}h:{within_auc(crec, yy, np.repeat((ui > 0) & (dh >= lo) & (dh < hi), 10)):.4f}' for lo, hi in DBF)}")
    print(f"ex_cos old,                                                   u_imp > 0: {' '.join(f'{lo}-{hi}h:{within_auc(cold, yy, np.repeat((ui > 0) & (dh >= lo) & (dh < hi), 10)):.4f}' for lo, hi in DBF)}")
    del Fi, FiB, V
say("done")
