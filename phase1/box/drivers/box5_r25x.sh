#!/usr/bin/env bash
# R44 verdict (laptop 3 Nov 11:29): R25 gains that count are in the MNL nets -> box5:
#   (A) NEW R25 J40d net on K20: J40d cols with SPHFIT_TAG=_lw_r25 on box5's K20 lineage (cuts d1-7 in two waves), appended to J26 K20
#       arm-a inputs (box/work/box5_j26k20/mx_a_*), net on the K20 R25 cache (box/work/i2c_r25_k20), seeds 0,1 -> box5_r25j40dk20;
#   (B) 4-seed R25 J40d K16: seeds 2,3 of box5_r25j40dk16b (box5_r40.sh inputs box/work/box5_j40d_r25/mx_d_*) -> box5_r25j40dk16b4.
#   Gates: box/pretest.py over combo10bag4 (combo13's val side not on box-results yet); B also as a replacement over kept +
#   box5_r18j40dk16. Val sides uploaded, then finals on the R25 final caches (box5_r40.sh builds them) -> ev uploaded.
#   nohup bash box/drivers/box5_r25x.sh > box/logs/box5_r25x.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
TAG=_lw_r25; BASEC=box/work/combo10/combo10bag4_va.npy; PK="python $B/box/drivers/box4_peak.py"
JW=$B/box/work/box5_j40d_r25k20; J16=$B/box/work/box5_j40d_r25; C16=$B/box/work/i2c_r25_k16; C20=$B/box/work/i2c_r25_k20; mkdir -p $JW
say() { echo "$(date -u '+%F %T') UTC $*"; }
pre() { python box/pretest.py --name $1_c10b4 --val $2 --val-rows $3 --base $BASEC > box/logs/box5_pretest_$1.log 2>&1 || true
  echo "  $1 over combo10bag4: $(grep -h -E 'alone|^PRETEST' box/logs/box5_pretest_$1.log | tr '\n' ' ')"; }
rep() { g=box/logs/box5_gate_$1_$2.log; bash box/drivers/box5_gate.sh box5_kept/kept_$2.json gate --name $1_vs_$2 --val $3 --val-rows $4 > $g 2>&1 || true
  echo "  $1 replacement over $2: $(grep -h -E '^GATE' $g) | $(grep -h 'house refit' $g | grep -oE 'weight [0-9.]+/48')"; }
upva() { U=box/work/box5_upload; cp $2 $U/$1_va.npy; cp $3 $U/$1_Rva.npy; for f in va Rva; do python box/ghrel.py upload box-results $U/$1_$f.npy >/dev/null; done; say "uploaded $1_{va,Rva}"; }
upev() { python -c "
import numpy as np; v=np.load('$2'); R=np.load('$3'); n=len(np.load('data/eval.npz')['r_rowid'])
assert len(v)==len(R)==n and len(np.unique(R))==n and np.isfinite(v).all(), (len(v), len(R), n)" || { say "$1 ev CHECK FAILED"; return 1; }
  U=box/work/box5_upload; cp $2 $U/$1_ev.npy; cp $3 $U/$1_Rev.npy; for f in ev Rev; do python box/ghrel.py upload box-results $U/$1_$f.npy >/dev/null; done; say "uploaded $1_{ev,Rev}"; }
net() { [ -f $6 ] || env $1 LOSS=mnl SEED=$2 TAG=$3 DATA_DIR=$4 $5 N_THREADS=20 $PK python box/box3_mnlx.py $7 > box/logs/$3_${7}_s$2.log 2>&1; }
avgn() { python -c "
import numpy as np, sys; from scipy.stats import rankdata
fs=sys.argv[2:]; xs=[rankdata(np.load(f)) for f in fs]; np.save(sys.argv[1], sum(xs)/(len(xs)*len(xs[0])))
print('  seed corr min', round(min(np.corrcoef(xs)[i,j] for i in range(len(xs)) for j in range(i)),4), 'n', len(xs))" "$@"; }

say "R25x box5 start"
cmp -s box/work/k20/v_Rtr.npy $C20/v_Rtr.npy && cmp -s box/work/k20/v_Rva.npy $C20/v_Rva.npy || { say "K20 R25 val cache rows differ"; exit 1; }
# (B) K16 seeds 2,3 val, as soon as R40's seeds 0,1 inputs exist (they do) -- run now
TB=box5_r25j40dk16b
net "EXPO_TR=$J16/mx_d_tr.npy EXPO_VA=$J16/mx_d_va.npy" 2 $TB $C16 CACHE_PRE=v_ $C16/v_${TB}_va_seed2.npy val &
net "EXPO_TR=$J16/mx_d_tr.npy EXPO_VA=$J16/mx_d_va.npy" 3 $TB $C16 CACHE_PRE=v_ $C16/v_${TB}_va_seed3.npy val &
# (A) K20 J40d R25 cols, two waves
for wave in "1 2 3 4" "5 6 7"; do
  for d in $wave; do [ -f $JW/part_c$d.npz ] || env STEP=cut DAY=$d CACHE=box/work/k20 K=20 W=$JW SPHFIT_TAG=$TAG OMP_NUM_THREADS=10 \
      OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10 python box/box5_j40d_cols.py > box/logs/box5_j40dr25k20_c$d.log 2>&1 & done
  for d in $wave; do until [ -f $JW/part_c$d.npz ]; do grep -q Traceback box/logs/box5_j40dr25k20_c$d.log && { say "K20 cut $d FAILED"; exit 1; }; sleep 15; done; done
done
for m in val final; do [ -f $JW/j40d_$m.npz ] || STEP=assemble MODE=$m CACHE=box/work/k20 K=20 W=$JW OUT=$JW/j40d_$m.npz python box/box5_j40d_cols.py; done
python - <<'PY'
import numpy as np
J = "box/work/box5_j26k20/"; W = "box/work/box5_j40d_r25k20/"; C = "box/work/k20/"
for m, pre, a, b in (("val", "v_", "tr", "va"), ("final", "final_", "ftr", "fev")):
    z = np.load(W + f"j40d_{m}.npz")
    assert np.array_equal(z["Rtr"], np.load(C + f"{pre}Rtr.npy")) and np.array_equal(z["Rte"], np.load(C + ("v_Rva.npy" if m == "val" else "final_Rev.npy")))
    for part, F in ((a, z["Ftr"]), (b, z["Ate"])):
        X = np.load(J + f"mx_a_{part}.npy", mmap_mode="r"); assert len(X) == len(F)
        np.save(W + f"mx_d_{part}.npy", np.hstack([np.asarray(X), F]).astype(np.float32))
    print(f"J40D_R25_K20_INPUTS_OK {m}: {X.shape[1]} + {F.shape[1]} cols", flush=True)
PY
TA=box5_r25j40dk20
net "EXPO_TR=$JW/mx_d_tr.npy EXPO_VA=$JW/mx_d_va.npy" 0 $TA $C20 CACHE_PRE=v_ $C20/v_${TA}_va_seed0.npy val &
net "EXPO_TR=$JW/mx_d_tr.npy EXPO_VA=$JW/mx_d_va.npy" 1 $TA $C20 CACHE_PRE=v_ $C20/v_${TA}_va_seed1.npy val &
wait
for s in 0 1; do echo "  $TA s$s: $(grep -h 'val AUC' box/logs/${TA}_val_s$s.log | tail -1 | grep -oE 'val AUC [0-9.]+')"; done
for s in 2 3; do echo "  $TB s$s: $(grep -h 'val AUC' box/logs/${TB}_val_s$s.log | tail -1 | grep -oE 'val AUC [0-9.]+')"; done
avgn $C20/v_${TA}_va.npy $C20/v_${TA}_va_seed0.npy $C20/v_${TA}_va_seed1.npy; pre $TA $C20/v_${TA}_va.npy $C20/v_Rva.npy; upva $TA $C20/v_${TA}_va.npy $C20/v_Rva.npy
until [ -f $C16/v_${TB}_va_seed0.npy ] && [ -f $C16/v_${TB}_va_seed1.npy ]; do sleep 30; done
avgn $C16/v_${TB}4_va.npy $C16/v_${TB}_va_seed0.npy $C16/v_${TB}_va_seed1.npy $C16/v_${TB}_va_seed2.npy $C16/v_${TB}_va_seed3.npy
pre ${TB}4 $C16/v_${TB}4_va.npy $C16/v_Rva.npy; rep ${TB}4 live8_plus_r18j40dk16 $C16/v_${TB}4_va.npy $C16/v_Rva.npy; upva ${TB}4 $C16/v_${TB}4_va.npy $C16/v_Rva.npy
say "R25x val done; finals"
until [ -f $C20/R25_FINAL_CACHE_READY ] && [ -f $C16/R25_FINAL_CACHE_READY ]; do sleep 30; done
net "EXPO_TR=$JW/mx_d_ftr.npy EXPO_EV=$JW/mx_d_fev.npy" 0 $TA $C20 FINAL_K=20 $C20/${TA}_ev_seed0.npy final &
net "EXPO_TR=$JW/mx_d_ftr.npy EXPO_EV=$JW/mx_d_fev.npy" 1 $TA $C20 FINAL_K=20 $C20/${TA}_ev_seed1.npy final &
net "EXPO_TR=$J16/mx_d_ftr.npy EXPO_EV=$J16/mx_d_fev.npy" 2 $TB $C16 FINAL_K=16 $C16/${TB}_ev_seed2.npy final &
net "EXPO_TR=$J16/mx_d_ftr.npy EXPO_EV=$J16/mx_d_fev.npy" 3 $TB $C16 FINAL_K=16 $C16/${TB}_ev_seed3.npy final &
wait
avgn $C20/${TA}_ev.npy $C20/${TA}_ev_seed0.npy $C20/${TA}_ev_seed1.npy && upev $TA $C20/${TA}_ev.npy $C20/final_Rev.npy
until [ -f $C16/${TB}_ev_seed0.npy ] && [ -f $C16/${TB}_ev_seed1.npy ]; do sleep 30; done   # seeds 0,1 finals come from box5_r40.sh
avgn $C16/${TB}4_ev.npy $C16/${TB}_ev_seed0.npy $C16/${TB}_ev_seed1.npy $C16/${TB}_ev_seed2.npy $C16/${TB}_ev_seed3.npy && upev ${TB}4 $C16/${TB}4_ev.npy $C16/final_Rev.npy
say "R25x box5 done"
