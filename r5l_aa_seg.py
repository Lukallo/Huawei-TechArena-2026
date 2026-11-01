#!/usr/bin/env python3
"""Q0 step 1: where ACTOR-ALCHEMIST's V31 eval predictions disagree with ours, by segment.

Reads their public CSV and ensemble.npz (V30 baseline = 95% of V31, plus the V31 MLP head) from data/aa/repo,
our board submission (team greedy tsn) and our MNL net eval probabilities (for P(any) levels and shares).

  python r5l_aa_seg.py            # prints tables, writes data/aa/seg.txt
"""
import csv
import gzip
import sys

import numpy as np
import polars as pl
from scipy.stats import rankdata, spearmanr

D = "data"
OUT = open(f"{D}/aa/seg.txt", "w", encoding="utf-8")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.write(s + "\n")


E = np.load(f"{D}/eval.npz")
rid = E["r_rowid"]; rev = E["r_ev"]
pos = {r: i for i, r in enumerate(rid.tolist())}

with gzip.open(f"{D}/aa/repo/assets/reference.csv.gz", "rt", encoding="utf-8", newline="") as fh:
    rd = csv.reader(fh); next(rd); rows = list(rd)
aa_order = np.array([pos[r[0]] for r in rows])          # AA CSV row j -> our eval row index
aa = np.empty(len(rid)); aa[aa_order] = [float(r[1]) for r in rows]
with np.load(f"{D}/aa/repo/assets/ensemble.npz", allow_pickle=False) as z:
    v30 = np.empty(len(rid)); v30[aa_order] = z["baseline"].ravel()
    head = np.empty(len(rid)); head[aa_order] = z["head_reference"].ravel()


def load_csv(f):
    d = pl.read_csv(f); m = dict(zip(d["rowid"].to_list(), d["predicted_probability"].to_numpy()))
    return np.array([m[r] for r in rid.tolist()])


us = load_csv(sys.argv[1] if len(sys.argv) > 1 else "submission_team_greedy_tsn.csv")
# our eval arrays (X, MNL nets) are in final_Rev order: element j belongs to eval row R[j]
R = np.load(f"{D}/final_Rev.npy"); X = np.load(f"{D}/final_Xev.npy", mmap_mode="r")
mnl = np.empty(len(R)); mnl[R] = np.mean([np.load(f"{D}/mnl_tsf_k{k}_ev_seed{s}.npy") for k in (20, 24) for s in (0, 1)], 0)
cols = open(f"{D}/final_cols.txt").read().split()
inv = np.empty(len(R), int); inv[R] = np.arange(len(R))
g = lambda c: np.asarray(X[:, cols.index(c)])[inv]       # feature in eval-row order

say(f"rows {len(rid)}, events {rev.max() + 1}")
sp = lambda a, b: spearmanr(a, b).correlation
say(f"Spearman AA vs ours {sp(aa, us):.4f}; V30 vs ours {sp(v30, us):.4f}; V31head vs ours {sp(head, us):.4f}; "
    f"AA vs V30 {sp(aa, v30):.5f}; V31head vs V30 {sp(head, v30):.4f}; AA vs our MNL {sp(aa, mnl):.4f}; ours vs our MNL {sp(us, mnl):.4f}")
say(f"mean p: AA {aa.mean():.5f}  V30 {v30.mean():.5f}  head {head.mean():.5f}  our MNL {mnl.mean():.5f}")

ra, ru = rankdata(aa) / len(aa), rankdata(us) / len(us)
d = ra - ru
rep = g("in_hist_cnt"); hl = g("h_len"); hrs = g("hrs_since_cut"); iimp = g("i_imp"); uimp = g("u_imp")
q = np.quantile(iimp, [.2, .4, .6, .8])
segs = {"all": np.ones(len(d), bool), "repeat": rep > 0, "non-repeat": rep == 0, "new user (u_imp=0)": uimp == 0,
        "h_len 0": hl == 0, "h_len 1-4": (hl >= 1) & (hl < 5), "h_len 5-9": (hl >= 5) & (hl < 10),
        "h_len 10-19": (hl >= 10) & (hl < 20), "h_len 20": hl >= 20}
for j, (lo, hi) in enumerate(zip([-np.inf, *q], [*q, np.inf])):
    segs[f"item pop q{j + 1}"] = (iimp > lo) & (iimp <= hi)
for lo, hi in [(0, 12), (12, 24), (24, 48), (48, 96), (96, 1e9)]:
    segs[f"delay {lo}-{hi if hi < 1e9 else ''}h"] = (hrs >= lo) & (hrs < hi)
say("\nsegment                 share   rankAA-rankUs   mean|d|   Spearman-in-seg   AA mean p   MNL mean p")
for k, m in segs.items():
    say(f"{k:22s} {m.mean():6.3f}   {d[m].mean():+.4f}        {np.abs(d[m]).mean():.4f}    {sp(aa[m], us[m]):.4f}"
        f"           {aa[m].mean():.4f}     {mnl[m].mean():.4f}")

# event level: P(any) level and within-event shares
n = rev.max() + 1
S_aa = np.bincount(rev, aa, n); S_mn = np.bincount(rev, mnl, n)
lg = lambda s: np.log(np.clip(s, 1e-6, None) / np.clip(1 - s, 1e-6, None))
say(f"\nevent sum p: AA mean {S_aa.mean():.4f}, MNL mean {S_mn.mean():.4f}; Spearman of event sums {sp(S_aa, S_mn):.4f}")
U = np.bincount(rev, ru, n) / 10; A = np.bincount(rev, ra, n) / 10
say(f"event mean-rank Spearman AA vs ours {sp(A, U):.4f}")
sh_a = aa / S_aa[rev]; sh_m = mnl / S_mn[rev]
say(f"within-event share corr (log) AA vs MNL {np.corrcoef(np.log(sh_a), np.log(sh_m))[0, 1]:.4f}")
# within-event Spearman, averaged
r_aa = np.zeros(len(aa)); r_us = np.zeros(len(aa))
o = np.lexsort((aa, rev)); r_aa[o] = np.tile(np.arange(10), n)
o = np.lexsort((us, rev)); r_us[o] = np.tile(np.arange(10), n)
w_rho = 1 - 6 * np.bincount(rev, (r_aa - r_us) ** 2, n) / (10 * 99)
say(f"within-event Spearman AA vs ours: mean {w_rho.mean():.4f}, median {np.median(w_rho):.4f}; "
    f"top-1 agreement {(np.bincount(rev, (r_aa == 9) & (r_us == 9), n) > 0).mean():.4f}")

# variance decomposition of rank disagreement: between-event part vs within-event part
dm = np.bincount(rev, d, n) / 10
say(f"rank-diff variance: total {d.var():.6f}, between-event {dm[rev].var():.6f} "
    f"({dm[rev].var() / d.var():.2%}), within-event {(d - dm[rev]).var():.6f}")
# what drives the between-event disagreement?
ev_first = np.zeros(n, int); ev_first[rev[::-1]] = np.arange(len(rev))[::-1]
fe = {"h_len": hl[ev_first], "hrs": hrs[ev_first], "u_imp": uimp[ev_first],
      "n_repeat": np.bincount(rev, rep > 0, n), "AA logit P(any)": lg(S_aa), "MNL logit P(any)": lg(S_mn)}
for k, v in fe.items():
    say(f"  corr(event rank diff AA-ours, {k:16s}) {sp(dm, v):+.4f}")
# within-event: does AA put more weight on repeats / popularity than ours?
dw = d - dm[rev]
for k, v in {"repeat": (rep > 0).astype(float), "log i_imp": np.log1p(iimp), "i_ctr": g("i_ctr"),
             "in_hist_age_h": np.where(rep > 0, g("in_hist_age_h"), np.nan), "svd_hq_cos": g("svd_hq_cos")}.items():
    ok = np.isfinite(v)
    say(f"  corr(within-event rank diff, {k:14s}) {sp(dw[ok], v[ok]):+.4f}")
np.save(f"{D}/aa/aa_ev.npy", aa); np.save(f"{D}/aa/v30_ev.npy", v30); np.save(f"{D}/aa/head_ev.npy", head)
say("saved data/aa/{aa,v30,head}_ev.npy in our eval-row order")
