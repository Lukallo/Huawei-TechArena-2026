#!/usr/bin/env python3
"""R3 residual map (box3, 3 Nov): where combo10 loses global AUC vs the twin's intrinsic cohort profile.

Reuses magpie's audit (tools/loop/mg_error_audit.py on origin/loop-magpie: build_cohorts + audit, unchanged) on combo10's val
side (box2_combo10_va.npy, pool va_rowidx order) and combo6 for reference. Adds R3's two extra user segments: warm-up-only
(history but no pre-C4 impression rows) and cold (neither). Per cohort:
  stake = (ratio_real - ratio_twin) * pair_share * (1 - AUC_global)
= the global-AUC gain if that cohort's loss/pair ratio fell to the twin true-p ceiling's ratio (twin ratios are model-independent,
taken from magpie's twin run, research_notes/2026-11-03_magpie_error_audit.md; data_twin_real lives on Luka's laptop only).
Positive stakes sum to the reachable redistribution; the twin ceiling itself (0.882) is mostly Bayes-limited (magpie C4 oracle).
  python box/box3_r3.py            (COMBO_VA=<combo val side, pool va_rowidx order> to map another combo; default combo10)
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

S = os.environ.get("SCR", "/tmp")
src = subprocess.run(["git", "show", "origin/loop-magpie:tools/loop/mg_error_audit.py"], capture_output=True, text=True, check=True).stdout
os.environ.setdefault("POOL", "adx/pool_rg/pool_r6_rg.npz")
os.environ.setdefault("ZIPDIR", "box/work/box3/carry")             # combo6_va.npy, a2_va.npy, va_rowidx.npy (box2_a2_combos_va.zip)
os.environ.setdefault("DLDIR", "box/work/box3/manifest")           # box2_j18g6x_va.npy, box2_j18g6_Rva.npy
g = {"__name__": "mg_audit"}
exec(src.split("C, _, expo = build_cohorts")[0], g)
y, ri, align, build_cohorts, audit = g["y"], g["ri"], g["align"], g["build_cohorts"], g["audit"]
c10 = align(np.load(os.environ.get("COMBO_VA", "box/work/box3/repro/combo10_va.npy")).ravel(), np.load("box/work/box3/carry/va_rowidx.npy").astype(np.int64))
c6 = g["M"]["combo6"]
C, _, expo = build_cohorts("data", y)
# R3 extra segments: warm-up-only / cold users
T = np.load("data/train.npz"); C4 = g["C4"]
pre = (T["e_ts"] < C4)[T["r_ev"]]
uimp = np.bincount(T["r_user"][pre], minlength=54456)[T["r_user"][ri]]
hl = np.diff(T["h_off"])[T["r_ev"][ri]]
C["user_kind"] = (np.select([(uimp == 0) & (hl == 0), (uimp == 0) & (hl > 0)], [0, 1], 2), ["cold (no imp, no hist)", "warm-up only", "has pre-C4 imp"])
R = audit(C, y, {"combo10": c10, "combo6": c6})
TWIN = {("h_len", "0"): 0.807, ("h_len", "1-4"): 0.919, ("h_len", "5-9"): 1.002, ("h_len", "10-20"): 1.016,
        ("item_pre_clk", "0"): 1.262, ("item_pre_clk", "1-2"): 0.935, ("item_pre_clk", "3-5"): 1.018, ("item_pre_clk", "6-10"): 1.000,
        ("item_pre_clk", "11+"): 1.000, ("repeat", "fresh"): 1.011, ("repeat", "repeat"): 0.469,
        ("delay", "0-6h"): 1.022, ("delay", "6-24h"): 1.005, ("delay", "24-48h"): 0.977, ("delay", "48h+"): 0.971,
        ("expo_conc", "no pre-imp"): 0.942, ("cand_in_top_group", "other group"): 1.004, ("cand_in_top_group", "user's top group"): 0.984,
        ("has_click", "no-click event"): 1.081, ("has_click", "click event"): 0.982}
uq = expo["uq"]; ul = ["0", f"1-{int(uq[0])}", f"{int(uq[0])+1}-{int(uq[1])}", f"{int(uq[1])+1}-{int(uq[2])}", f">{int(uq[2])}"]
for lab, tw in zip(ul, (0.942, 0.972, 1.000, 1.018, 1.015)):
    TWIN[("user_pre_imp", lab)] = tw
q = expo["q"]
for lab, tw in zip([f"top<{q[0]:.2f}", "mid", f"top>={q[1]:.2f}"], (1.016, 1.004, 0.992)):
    TWIN[("expo_conc", lab)] = tw
rows = []
for cname in C:
    for r in R[cname]:
        if r["model"] != "combo10":
            continue
        r6 = [x for x in R[cname] if x["model"] == "combo6" and x["bin"] == r["bin"]][0]
        tw = TWIN.get((cname, r["bin"]))
        one_minus = 1 - r["global_auc"]
        stake = (r["ratio"] - tw) * r["pair_share"] * one_minus if tw is not None else np.nan
        rows.append(dict(cohort=cname, bin=r["bin"], rows=r["row_share"], pairs=r["pair_share"], loss=r["loss_share"],
                         ratio=r["ratio"], twin=tw, stake=stake, auc_in=r["auc_in"], wslate=r["within_slate"],
                         d_auc_in_vs_c6=r["auc_in"] - r6["auc_in"], d_wslate_vs_c6=r["within_slate"] - r6["within_slate"]))
D = pd.DataFrame(rows)
print(f"combo10 global AUC {R['h_len'][0]['global_auc']:.5f}  (combo6 {[x for x in R['h_len'] if x['model']=='combo6'][0]['global_auc']:.5f})")
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
print(D.round({"rows": 3, "pairs": 3, "loss": 3, "ratio": 3, "twin": 3, "stake": 5, "auc_in": 4, "wslate": 4, "d_auc_in_vs_c6": 4, "d_wslate_vs_c6": 4}).to_string(index=False))
print("\nTop stakes (positive):")
print(D[D.stake > 0].sort_values("stake", ascending=False)[["cohort", "bin", "pairs", "ratio", "twin", "stake"]].round(5).to_string(index=False))
for cname in ("h_len", "item_pre_clk", "user_pre_imp"):
    sub = D[D.cohort == cname]
    print(f"sum of positive stakes in {cname}: {sub.stake.clip(lower=0).sum():+.5f}")
D.to_csv(os.environ.get("R3_OUT", "box/work/box3/r3_table.csv"), index=False)
json.dump({k: v for k, v in R.items() if k.endswith("__cells")}, open("box/work/box3/r3_cells.json", "w"))
