#!/usr/bin/env bash
# osprey (box6) J44: J40d rare-item cols (box/box5_j40d_cols.py, unchanged) on box6's K24 cache, merged with expoBg6, as EXPO_EXTRA in the
# J21 head (l15_l14hg6 = box2_jg_head.sh recipe: LIN=l14, NSEED 6, MNL_SEEDS 3) in osprey's K24 J18 worktree (loop-magpie@d874297).
set -uo pipefail
cd "$(dirname "$0")/../.."; B=$PWD; . .venv/bin/activate
WT=$B/../box6_jobs/j18k24; C=$B/box/work/k24; W=$B/box/work/osp_j40d; PK=$B/box/drivers/box6_peak.py; L=$B/box/logs; mkdir -p $W
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
cutday() { [ -f $W/part_c$1.npz ] || OMP_NUM_THREADS=30 OPENBLAS_NUM_THREADS=30 MKL_NUM_THREADS=30 STEP=cut DAY=$1 CACHE=$C K=24 W=$W LAM=1000 \
    python $PK python -u box/box5_j40d_cols.py > $L/osp_j44_cut_d$1.log 2>&1; say "cut d$1: $(tail -n 1 $L/osp_j44_cut_d$1.log | cut -c1-90)"; }
for g in "1 2 3" "4 5 6" "7"; do for d in $g; do cutday $d & done; wait; done
for d in 1 2 3 4 5 6 7; do [ -f $W/part_c$d.npz ] || { say "missing part d$d"; exit 1; }; done
for m in val final; do [ -f $W/j40d_$m.npz ] || STEP=assemble MODE=$m CACHE=$C K=24 W=$W OUT=$W/j40d_$m.npz python -u box/box5_j40d_cols.py > $L/osp_j44_asm_$m.log 2>&1
  say "assemble $m: $(tail -n 1 $L/osp_j44_asm_$m.log | cut -c1-120)"; done
python - <<P || { say "merge FAILED"; exit 1; }
import numpy as np
for m in ("val", "final"):
    a = np.load("$WT/box/work/l15/expoBg6_" + m + ".npz"); b = np.load("$W/j40d_" + m + ".npz")
    assert str(a["mode"]) == str(b["mode"]) == m and np.array_equal(a["Rtr"], b["Rtr"]) and np.array_equal(a["Rte"], b["Rte"]), m + ": rows differ"
    out = {k: a[k] for k in a.files}
    out["Ftr"] = np.hstack([a["Ftr"], b["Ftr"]]).astype(np.float32); out["Ate"] = np.hstack([a["Ate"], b["Ate"]]).astype(np.float32)
    out["names"] = np.r_[a["names"], b["names"]]
    np.savez("$WT/box/work/l15/expoBg6r_" + m + ".npz", **out); print(m, "expoBg6", a["Ftr"].shape[1], "+ j40d", b["Ftr"].shape[1], "->", out["Ftr"].shape)
P
say "merged"
headrun() { m=$1; pre=$([ $m = val ] && echo v_ || echo final_)
  (cd $WT && POOL=$B/adx/pool_rg/pool_r6_rg.npz .venv/bin/python $PK env STEP=head HMODE=$m CACHE=$C PRE=$pre LIN=l14 CD=data_l15/l14 \
     EXPO=$C/expo_$m.npz EXPO_EXTRA=box/work/l15/expoBg6r_$m.npz NSEED=6 MNL_SEEDS=3 NT=${NT:-48} OUT=box/work/l15 NAME=osp_l14hg6r \
     .venv/bin/python -u mg_head.py) > $L/osp_j44_head_$m.log 2>&1
  say "head $m: $(grep -hE 'VAL |wrote|peak RSS' $L/osp_j44_head_$m.log | tr '\n' ' ' | cut -c1-260)"; }
headrun val; touch $W/J44_VAL_DONE
[ "${FINAL:-0}" = 1 ] && { headrun final; touch $W/J44_FINAL_DONE; }
say "J44 done"
