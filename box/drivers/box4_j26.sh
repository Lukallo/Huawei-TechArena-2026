#!/usr/bin/env bash
# box4 J26 (K24): all-blocks MNL net = G6 MNL exposure net + L14 b0 per-day columns (arm a) [+ L28 expoB (arm b)].
# Worktree ../box4_j26 = loop-magpie@d874297 (box2_J18_RECIPE.md commit) for the L14 b0 cols (mg_head.py STEP=cols, b0 config
# of mg_l15_driver.sh) and mg_l28_expoB.py; caches box/work/k24 (box4_fam2.sh), G6 extras box/work/box4_g6x_{val,final}.npz.
# Inputs box/box4_j26_inputs.py; nets box/box3_mnlx.py LOSS=mnl, seeds 0,1 per arm, rank average; gates (box4 wrapper):
#   add  = vs pool + live kept (8 fam, 0.81802)            -> compare with box4_mnlx_g6s23 +0.00013 (same K, G6 only)
#   over = vs pool + live kept + box4_mnlx_g6s23 (w 8)     -> does L14 add anything beyond the G6 MNL net it would replace
# Uploads box4_j26{a,b}_{va,Rva,ev,Rev}.npy. Resumable (skips existing outputs).
#   nohup bash box/drivers/box4_j26.sh > box/logs/box4_j26.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); J=$(cd $B/../box4_j26 && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; C=$B/box/work/k24; W=$B/box/work/box4_j26; mkdir -p $W/l14 box/logs
L14="MG_ADAPTERS=mg_l9_adapters K=24 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean"
say() { echo "$(date -u '+%F %T') UTC $*"; }
export POOL=$B/adx/pool_rg/pool_r6_rg.npz
say "J26 box4 K24 start"
# 1. L14 b0 columns (val d1-4, final d1-7) + expoB (val, final), all in parallel
cols() { m=$1; d=$2; p=$([ $m = val ] && echo v_ || echo final_); o=$W/l14/mg_head_l14_${m}_c$d.npz
  [ -f $o ] || (cd $J && env $L14 STEP=cols LIN=l14 HMODE=$m DAY=$d CACHE=$C PRE=$p CD=$W/l14 OMP_NUM_THREADS=4 \
     OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 $PK $B/.venv/bin/python -u mg_head.py > $B/box/logs/box4_j26_cols_${m}_d$d.log 2>&1)
  [ -f $o ] && echo "  cols $m d$d $(grep -h 'Maximum resident' $B/box/logs/box4_j26_cols_${m}_d$d.log)" || echo "  cols $m d$d FAILED"; }
expob() { m=$1; p=$([ $m = val ] && echo v_ || echo final_); o=$W/expoB_$m.npz
  [ -f $o ] || (cd $J && env MODE=$m CACHE=$C PRE=$p EXPO=$C/expo_$m.npz OUT=$o OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
     $PK $B/.venv/bin/python -u mg_l28_expoB.py > $B/box/logs/box4_j26_expoB_$m.log 2>&1)
  [ -f $o ] && echo "  expoB $m $(grep -h 'Maximum resident' $B/box/logs/box4_j26_expoB_$m.log)" || echo "  expoB $m FAILED"; }
export -f cols expob; export PK C W J B L14
{ for d in 1 2 3 4; do echo "cols val $d"; done; for d in 1 2 3 4 5 6 7; do echo "cols final $d"; done
  echo "expob val"; echo "expob final"; } | xargs -P 13 -L 1 bash -c '$0 "$@"'
for d in 1 2 3 4; do [ -f $W/l14/mg_head_l14_val_c$d.npz ] || { say "missing val cols d$d: stop"; exit 1; }; done
for d in 1 2 3 4 5 6 7; do [ -f $W/l14/mg_head_l14_final_c$d.npz ] || { say "missing final cols d$d: stop"; exit 1; }; done
for m in val final; do [ -f $W/expoB_$m.npz ] || { say "missing expoB $m: stop"; exit 1; }; done
grep -h -E "corr|match|EXPO check" box/logs/box4_j26_expoB_val.log | tail -3 || true
# 2. inputs: arm a = expo + G6 + L14; arm b = + expoB
for arm in a b; do for m in val final; do
  o=$W/mx_$arm; f=$([ $m = val ] && echo ${o}_va.npy || echo ${o}_fev.npy); [ -f $f ] && continue
  env MODE=$m DIR=$C G6X=$B/box/work/box4_g6x_$m.npz L14=$W/l14 OUT=$o $([ $arm = b ] && echo EXPOB=$W/expoB_$m.npz) \
    python -u box/box4_j26_inputs.py | tee -a box/logs/box4_j26_inputs.log
done; done
# 3. MNL nets: val (4 procs) then final (4 procs), 22 threads each
net() { arm=$1; s=$2; m=$3; T=box4_j26$arm
  if [ $m = val ]; then [ -f $C/v_${T}_va_seed$s.npy ] || EXPO_TR=$W/mx_${arm}_tr.npy EXPO_VA=$W/mx_${arm}_va.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C CACHE_PRE=v_ N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1
  else [ -f $C/${T}_ev_seed$s.npy ] || EXPO_TR=$W/mx_${arm}_ftr.npy EXPO_EV=$W/mx_${arm}_fev.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C FINAL_K=24 N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1; fi; }
say "nets val"; net a 0 val & net a 1 val & net b 0 val & net b 1 val & wait
for arm in a b; do for s in 0 1; do echo "  $arm s$s: $(grep -h 'val AUC' box/logs/box4_j26${arm}_s$s.log | tail -1)"; done; done
say "nets final"; net a 0 final & net a 1 final & net b 0 final & net b 1 final & wait
# 4. rank averages, gates, uploads
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
C = "box/work/k24/"
for arm in "ab":
    T = f"box4_j26{arm}"; a, b = (np.load(C + f"v_{T}_va_seed{s}.npy") for s in (0, 1)); e0, e1 = (np.load(C + f"{T}_ev_seed{s}.npy") for s in (0, 1))
    np.save(C + f"v_{T}_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a))); np.save(C + f"{T}_ev.npy", (rankdata(e0) + rankdata(e1)) / (2 * len(e0)))
    print(arm, "seed corr val", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4), "ev", round(np.corrcoef(rankdata(e0), rankdata(e1))[0, 1], 4))
PY
python - <<'PY'
import json
K = json.load(open("box4_kept/kept_live8.json")); C = "/home/dcvetkovic/work/perftest/Huawei-TechArena-2026/box/work/k24/"
K.append(dict(name="box4_mnlx_g6s23", w=8.0, val=C + "v_box4_mnlx_g6s23_va.npy", val_rows=C + "v_Rva.npy", ev=C + "box4_mnlx_g6s23_ev.npy", ev_rows=C + "final_Rev.npy"))
json.dump(K, open("box4_kept/kept_live8_plus_mnlg6.json", "w"), indent=1)
PY
for arm in a b; do for base in live8 live8_plus_mnlg6; do
  g=box/logs/box4_gate_j26${arm}_$base.log
  [ -s $g ] || bash box/drivers/box4_gate.sh box4_kept/kept_$base.json gate --name box4_j26${arm}_vs_$base \
      --val $B/box/work/k24/v_box4_j26${arm}_va.npy --val-rows $B/box/work/k24/v_Rva.npy > $g 2>&1 || true
  echo "  j26$arm vs $base: $(grep -h -E '^GATE|alone' $g | tr '\n' ' ')"
done; done
U=box/work/box4_upload; mkdir -p $U
for arm in a b; do N=box4_j26$arm
  cp box/work/k24/v_${N}_va.npy $U/${N}_va.npy; cp box/work/k24/v_Rva.npy $U/${N}_Rva.npy
  cp box/work/k24/${N}_ev.npy $U/${N}_ev.npy; cp box/work/k24/final_Rev.npy $U/${N}_Rev.npy
  for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${N}_$f.npy; done
done
touch $W/J26_DONE; say "J26 box4 done"
