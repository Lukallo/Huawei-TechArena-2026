#!/usr/bin/env python3
"""Pre-upload checklist (Marsellus 22:06), run after box3's byte-identical rebuild; prints ONE line for the board.
(1) 529,390 rows, rowid order == adx/pool_rg/submission_r6_rg.csv (the shipped order), rowid set == data/eval.npz r_rowid,
    exactly 10 rows per eval event, header == submission.csv's, sha256(release asset) == sha256(rebuilt file);
(2) every kept member's eval scores (kept json ev / ev_rows = eval.npz row indices, as box/gate.py load_ev) have Spearman > 0
    with the final eval column; every offset has 0 < g <= 2 g_ref and Spearman(offset ev, final) > 0;
(3) the rebuilt val side's AUC (recomputed from the saved member files by the rebuild) matches the claimed val AUC to 1e-4.
  python box/box3_precheck.py --asset <downloaded csv> --rebuilt <rebuilt csv> --kept <local kept json> \
      --off <ev.npy>:<g>:<g_ref> [--off ...] --val <rebuilt val side npy> --val-auc <claimed in-sample AUC> --name combo14a
"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--asset", required=True); ap.add_argument("--rebuilt", required=True); ap.add_argument("--kept", required=True)
ap.add_argument("--off", action="append", default=[]); ap.add_argument("--val", required=True); ap.add_argument("--val-auc", type=float, required=True)
ap.add_argument("--name", required=True)
a = ap.parse_args()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
fails = []
c = pd.read_csv(a.asset); ref = pd.read_csv("adx/pool_rg/submission_r6_rg.csv"); ex = pd.read_csv("submission.csv", nrows=2)
E = np.load("data/eval.npz"); rid = E["r_rowid"].astype(str); rev = E["r_ev"]
ok_rows = len(c) == 529390; ok_order = np.array_equal(c.rowid.values, ref.rowid.values); ok_set = set(c.rowid) == set(rid)
ev_of = pd.Series(rev, index=rid); n_per = ev_of.loc[c.rowid.values].value_counts(); ok_10 = bool((n_per == 10).all())
ok_hdr = list(c.columns) == list(ex.columns); s_a, s_r = sha(a.asset), sha(a.rebuilt); ok_sha = s_a == s_r
p = c.predicted_probability.values; ok_rng = bool(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1)
for k, v in dict(rows=ok_rows, order=ok_order, rowid_set=ok_set, ten_per_event=ok_10, header=ok_hdr, sha256=ok_sha, range=ok_rng).items():
    if not v: fails.append(k)
final = pd.Series(p, index=c.rowid.values)
rho = {}
for m in json.load(open(a.kept)):
    r = rid[np.load(m["ev_rows"])]; v = np.load(m["ev"]).ravel()
    rho[m["name"]] = spearmanr(v, final.loc[r].values)[0]
neg = [n for n, x in rho.items() if not x > 0]
if neg: fails.append("member_corr:" + ",".join(neg))
offs = []
for o in a.off:
    pe, g, gref = o.split(":"); g, gref = float(g), float(gref); v = np.load(pe).ravel()
    ro = spearmanr(v, final.loc[rid].values)[0]; offs.append(f"{pe.split('/')[-1]} g {g} (ref {gref}) rho {ro:.3f}")
    if not (0 < g <= 2 * gref and ro > 0): fails.append(f"offset:{pe}")
y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"]; va = np.load(a.val); auc = roc_auc_score(y, va); ok_auc = abs(auc - a.val_auc) <= 1e-4
if not ok_auc: fails.append(f"val_auc {auc:.5f} vs {a.val_auc:.5f}")
print(f"PRECHECK {a.name}: {'PASS' if not fails else 'FAIL ' + ';'.join(fails)} | (1) rows {len(c):,}, order == submission_r6_rg {ok_order}, "
      f"rowid set == eval {ok_set}, 10/event {ok_10} ({len(n_per):,} events), header == submission.csv {ok_hdr}, range ok {ok_rng}, "
      f"sha256 asset == rebuilt {ok_sha} ({s_a[:12]}) | (2) members {len(rho)}: min Spearman(member ev, final) {min(rho.values()):.3f} "
      f"({min(rho, key=rho.get)}); offsets: {'; '.join(offs) if offs else 'none'} | (3) rebuilt val AUC {auc:.5f} vs claimed {a.val_auc:.5f} "
      f"(|d| {abs(auc - a.val_auc):.1e})")
