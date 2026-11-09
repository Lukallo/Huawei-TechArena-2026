#!/usr/bin/env bash
# osprey R70p: K24 production family (box/family.py recipe, SEEDS 1,2, no G6) on the twin v5 seed-6 cache with p* soft labels,
# applied to box6's REAL K24 val cache; controls: the real-0/1 family on the same real cache, and the twin's own 0/1 clicks -> real.
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate; L=box/logs; TWZ=../box6_jobs/r6/work_c4/twin5f_s6/twin.npz; M=box/work/osp_r70p; mkdir -p $M
until grep -q R70P_CACHE_DONE $L/osprey_r70p_cache.out; do pgrep -f "osprey_r70p_cach[e]" >/dev/null || { echo "cache driver gone"; exit 1; }; sleep 60; done
grep -q "cols == real" $L/osprey_r70p_cache.out || { echo "twin cache cols differ from real K24"; exit 1; }
f() { nm=$1; shift; env "$@" MODE=val NAME=$nm SEEDS=1,2 N_THREADS=24 python box/drivers/box6_peak.py python box/osprey_famp.py > $L/$nm.log 2>&1; grep -h "VAL \|SOFT:\|LOAD:" $L/$nm.log; }
f osp_r70p_twp DIR=box/work/tw5s6 SOFT=$TWZ SAVE=$M/p & f osp_r70p_twy DIR=box/work/tw5s6 SOFT=$TWZ SOFT_Y=1 SAVE=$M/y & f osp_r70p_ctl DIR=box/work/k24 & wait
f osp_r70p_realp DIR=box/work/k24 LOAD=$M/p & f osp_r70p_realy DIR=box/work/k24 LOAD=$M/y & wait
D=box/work/k24
for a in osp_r70p_realp osp_r70p_realy; do echo "== $a vs real 0/1 ctl"; python box/box5_r58_eval.py $D/fam_osp_r70p_ctl_pva_bag.npy $D/fam_osp_r70p_ctl_Rva.npy $D/fam_${a}_pva_bag.npy $D/fam_${a}_Rva.npy ../box6_dl/box2_combo13_va.npy 2>&1 | tail -n 9; done
echo R70P_DONE
