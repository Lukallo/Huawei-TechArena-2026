#!/usr/bin/env python3
"""box4 R91 USER RHYTHM (taste-free; Marsellus 20:44, round 6): per rg frame (box1's r84v_* val / r84s_* final exports), per row:
the scored event's user rhythm computed from data STRICTLY BEFORE that frame's cutoff c (asserted). No item / taste information.
Frame cutoffs: r84v_train_<c>_{day,first}_1737676800 -> c; r84v_score_1737676800_val_0 -> C4; r84s_train_<c>_*_1737936000 -> c;
r84s_score_1737936000_eval_0 -> C7. Row -> (user, event time): frame rowid -> train.npz row (box/work/box4_train_rowid.npy, verified
map) or eval.npz row (r_rowid).
Evidence < c: the user's train EVENTS with e_ts < c (impression events, has-click flag), and the user's CLICK times = logged clicks of
those events + history clicks (train + eval histories) with h_ts < c, deduped (user, ts).
Buckets: 8 = 4 hour-of-day blocks (UTC 0-6 / 6-12 / 12-18 / 18-24) x weekday / weekend of the event time.
Columns (r91_*): u_lognev log1p(events < c); u_ctr event click rate, Beta-shrunk (m 5) to the global rate; u_noclick_raw;
  b_share share of the user's events in the scored event's bucket ((n_b + 1) / (n + 8)); b_ctr bucket click rate shrunk to u_ctr (m 3);
  b_ratio b_ctr / u_ctr; h_last_imp / h_last_click log1p hours from the user's last event / click < c to the scored event (nan if none);
  gap_med log1p median hours between the user's consecutive events < c (nan if < 2); early = h_last_imp - gap_med;
  streak_nc trailing no-click events before c; n_click_hist log1p click times < c.
Output: OUT/r91_<frame stem without the r84v_/r84s_ prefix>.parquet (rowid + 13 cols, float32), one per frame.
  python box/box4_r91_rhythm.py      (OUT=box/work/r91)
"""
import glob
import os
import re
import time

import numpy as np
import pandas as pd
import polars as pl

t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
OUT = os.environ.get("OUT", "box/work/r91"); os.makedirs(OUT, exist_ok=True)
FR = sorted(glob.glob("box/work/r84v/r84v_*.parquet") + glob.glob("box/work/r84s/r84s_*.parquet")); assert len(FR) == 14, len(FR)
C4, C7 = 1737676800, 1737936000
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
# train events (impressions) and their has-click flag
eu, ets = T["e_user"].astype(np.int64), T["e_ts"].astype(np.int64)
anyc = np.zeros(len(ets), bool); np.logical_or.at(anyc, T["r_ev"], T["r_click"].astype(bool))
o = np.lexsort((ets, eu)); EU, ET, EC = eu[o], ets[o], anyc[o]
# click times: logged clicks + history clicks (train + eval), deduped (user, ts)
cu = [T["r_user"][T["r_click"].astype(bool)].astype(np.int64)]; ct = [ets[T["r_ev"]][T["r_click"].astype(bool)]]
for Z in (T, E):
    cu.append(np.repeat(Z["e_user"].astype(np.int64), np.diff(Z["h_off"]))); ct.append(Z["h_ts"].astype(np.int64))
CK = np.unique(np.stack([np.concatenate(cu), np.concatenate(ct)], 1), axis=0)           # sorted by user, ts
NU = int(max(eu.max(), E["e_user"].max(), CK[:, 0].max())) + 1
bucket = lambda t: ((t // 3600) % 24) // 6 + 4 * ((((t // 86400) + 3) % 7) >= 5)       # 1970-01-01 = Thursday -> Monday = 0
# rowid -> (user, ts)
trid = np.load("box/work/box4_train_rowid.npy"); tr_user = T["r_user"].astype(np.int64); tr_ts = ets[T["r_ev"]]
ev_user = E["r_user"].astype(np.int64); ev_ts = E["e_ts"][E["r_ev"]].astype(np.int64)
ix_tr = pd.Index(trid); ix_ev = pd.Index(E["r_rowid"])
g0 = EC.mean()
log(f"events {len(ET):,}, click times {len(CK):,}, users {NU:,}, global event ctr {g0:.4f}; frames {len(FR)}")


def side(c):
    m = ET < c; u, t, k = EU[m], ET[m], EC[m]; assert (t < c).all()
    n = np.bincount(u, minlength=NU).astype(float); kk = np.bincount(u, weights=k, minlength=NU)
    uctr = (kk + 5 * g0) / (n + 5)
    b = bucket(t); nb = np.bincount(u * 8 + b, minlength=NU * 8).reshape(NU, 8); kb = np.bincount(u * 8 + b, weights=k, minlength=NU * 8).reshape(NU, 8)
    last = np.full(NU, -1, np.int64); np.maximum.at(last, u, t)
    cm = CK[:, 1] < c; lastc = np.full(NU, -1, np.int64); np.maximum.at(lastc, CK[cm, 0], CK[cm, 1]); nck = np.bincount(CK[cm, 0], minlength=NU)
    same = np.r_[False, u[1:] == u[:-1]]; gap = np.where(same, np.r_[0, np.diff(t)], -1)
    gm = pd.Series(gap[same] / 3600.0).groupby(u[same]).median(); gmed = np.full(NU, np.nan); gmed[gm.index.values] = np.log1p(gm.values)
    # trailing no-click streak: events after the user's last clicked event (all events if none)
    st = np.r_[0, np.flatnonzero(~same[1:]) + 1] if len(u) else np.array([], int); idx = np.arange(len(u))
    lastk = np.full(NU, -1, np.int64); np.maximum.at(lastk, u[k], idx[k]); first = np.full(NU, -1, np.int64); first[u[st]] = st
    streak = np.where(n > 0, np.where(lastk >= 0, (first + n - 1) - lastk, n), 0).astype(float)
    return dict(n=n, uctr=uctr, nb=nb, kb=kb, last=last, lastc=lastc, gmed=gmed, streak=streak, nck=nck, kk=kk)


def cols(S, u, t, c):
    b = bucket(t); n = S["n"][u]; uc = S["uctr"][u]; nb = S["nb"][u, b]; kb = S["kb"][u, b]
    bctr = (kb + 3 * uc) / (nb + 3)
    hl = np.where(S["last"][u] >= 0, np.log1p((t - S["last"][u]) / 3600.0), np.nan)
    hc = np.where(S["lastc"][u] >= 0, np.log1p((t - S["lastc"][u]) / 3600.0), np.nan)
    assert (S["last"][u] < c).all() and (S["lastc"][u] < c).all()
    return {"r91_u_lognev": np.log1p(n), "r91_u_ctr": uc, "r91_u_noclick_raw": np.where(n > 0, 1 - S["kk"][u] / np.maximum(n, 1), np.nan),
            "r91_b_share": (nb + 1) / (n + 8), "r91_b_ctr": bctr, "r91_b_ratio": bctr / uc, "r91_h_last_imp": hl, "r91_h_last_click": hc,
            "r91_gap_med": S["gmed"][u], "r91_early": hl - S["gmed"][u], "r91_streak_nc": S["streak"][u],
            "r91_n_click_hist": np.log1p(S["nck"][u]), "r91_b_nev": np.log1p(nb)}


cache = {}
for f in FR:
    stem = os.path.basename(f)[5:-8]; c = int(re.search(r"train_(\d+)_", stem).group(1)) if stem.startswith("train_") else (C7 if "eval_0" in stem else C4)
    d = pl.read_parquet(f, columns=["rowid"]); rid = d["rowid"].to_numpy().astype(str)
    if "eval_0" in stem:
        p = ix_ev.get_indexer(rid); assert (p >= 0).all(); u, t = ev_user[p], ev_ts[p]
    else:
        p = ix_tr.get_indexer(rid); assert (p >= 0).all(), f"{stem}: {(p < 0).sum()} rowids not in train"; u, t = tr_user[p], tr_ts[p]
    assert (t >= c).all(), f"{stem}: rows before the frame cutoff"
    if c not in cache:
        cache[c] = side(c)
    F = cols(cache[c], u, t, c)
    out = pl.DataFrame({"rowid": rid, **{k: np.asarray(v, np.float32) for k, v in F.items()}})
    out.write_parquet(f"{OUT}/r91_{stem}.parquet")
    log(f"{stem} (c {c}): {len(rid):,} rows; means " + " ".join(f"{k[4:]} {np.nanmean(v):.3f}" for k, v in list(F.items())[:6]) +
        f"; nan h_last_imp {np.isnan(F['r91_h_last_imp']).mean():.3f}")
log("R91_OK")
