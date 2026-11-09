#!/usr/bin/env bash
# QUEUE J24 (box1), self-contained: G6 per rg4 frame (box/rgg6_frames.py) -> rgxg6_ frames -> r7_rg_lgbx.py seeds 0..6
# (val), rank-mean map -> gate vs pool + kept REPLACING rgxe and as an ADDITION -> if either passes (house >= +0.00010,
# >= 3/4) the submit side (seeds 0..6) + eval map. Writes box/work/j24/RESULT.txt, appends RESULTS.md + MESSAGES.md, pushes.
#   nohup bash box/drivers/j24.sh > box/logs/j24.log 2>&1 &        marker box/work/j24/DONE
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; J8=/home/dcvetkovic/work/nesto/jobs/j8; cd $R; mkdir -p box/work/j24
L=box/logs; F=$J8/data/rg/repo/data/feat; PY=$R/.venv/bin/python; W=box/work/j24
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 POLARS_MAX_THREADS=8
say() { echo "$(date '+%F %T') $*"; }
say "frames"; ($PY -u box/rgg6_frames.py val > $L/j24_frames_val.log 2>&1) & ($PY -u box/rgg6_frames.py submit > $L/j24_frames_sub.log 2>&1) & wait
grep -h 'cutoff' $L/j24_frames_val.log $L/j24_frames_sub.log | tail -14
ls $F/rgxg6_1737676800_val_0.parquet $F/rgxg6_1737936000_eval_0.parquet || { say "FRAMES FAILED"; echo FAIL > $W/DONE; exit 1; }
lgbx() { m=$1; s=$2; out=$3; ( cd $J8 && OMP_NUM_THREADS=10 .venv/bin/python -u r7_rg_lgbx.py --mode $m --seeds $s --extra rgxg6 $out ); }
say "val seeds 0-6"
for s in 0 1 2 3 4 5 6; do lgbx val $s "--pred-out $F/val_pred_rgxg6_s$s.parquet" > $L/j24_val_s$s.log 2>&1 & done; wait
grep -h 'val AUC' $L/j24_val_s*.log
V=$(ls $F/val_pred_rgxg6_s*.parquet | paste -sd,)
( cd $J8 && .venv/bin/python - "$V" <<'EOF'
import sys, numpy as np, polars as pl
P = np.load('pool_r6_rg.npz')
rid = pl.scan_csv('data/rg/repo/train.csv', schema_overrides={'rowid': pl.String}).select('rowid').collect(engine='streaming')['rowid'].to_numpy()
keys = rid[P['va_rowidx']].astype(str); rk = []
for f in sys.argv[1].split(','):
    p = pl.DataFrame({'rowid': keys}).join(pl.read_parquet(f, columns=['rowid', 'pred']), on='rowid', how='left')['pred'].to_numpy().astype(float)
    p = np.nan_to_num(p, nan=np.nanmean(p)); rk.append(pl.Series(p).rank().to_numpy() / len(p))
np.save('out_j8/va_rgxg6.npy', np.mean(rk, 0)); print('va_rgxg6 seeds', len(rk))
EOF
) >> $L/j24.log 2>&1
T=/home/dcvetkovic/work/nesto/gtmp_j24; rm -rf $T; mkdir -p $T/box && cd $T && for x in adx data .venv; do ln -s $R/$x $x; done; ln -s $R/box/work box/work; cp $R/box/gate.py box/
$PY -c "import json; k=json.load(open('$R/box/kept.json')); json.dump([f for f in k if f['name']!='rgxe'], open('box/kept.json','w'), indent=1)"
cd $T; $PY box/gate.py gate --name rgxg6_norgxe --val $J8/out_j8/va_rgxg6.npy --val-rows $J8/out_j8/pool_Rva.npy > $R/$W/gate_replace.txt 2>&1
cd $R; $PY box/gate.py gate --name rgxg6 --val $J8/out_j8/va_rgxg6.npy --val-rows $J8/out_j8/pool_Rva.npy > $W/gate_add.txt 2>&1
G1=$(grep '^GATE' $W/gate_replace.txt); G2=$(grep '^GATE' $W/gate_add.txt); A=$(grep alone $W/gate_add.txt)
say "replace: $G1"; say "add: $G2"
pass() { echo "$1" | grep -oE 'house [+-][0-9.]+ \(([34])/4\)' | awk '{split($2,a,"");} {v=$2+0; if (v>=0.0001) print "yes"}'; }
if [ -n "$(pass "$G1")$(pass "$G2")" ]; then
  say "PASS -> submit seeds 0-6"
  for s in 0 1 2 3 4 5 6; do lgbx submit $s "--out data/rg/repo/submission_rgxg6_s$s.csv" > $L/j24_sub_s$s.log 2>&1 & done; wait
  ( cd $J8 && .venv/bin/python - <<'EOF'
import glob, numpy as np, polars as pl
P = np.load('pool_r6_rg.npz'); E = np.load('data/eval.npz'); rid = E['r_rowid'].astype(str)
ix = pl.DataFrame({'rowid': rid, 'i': np.arange(len(rid))}); keys = P['ev_rowid'].astype(str); rk = []
for f in sorted(glob.glob('data/rg/repo/submission_rgxg6_s*.csv')):
    d = pl.read_csv(f, schema_overrides={'rowid': pl.String}); c = [x for x in d.columns if x != 'rowid'][0]
    p = pl.DataFrame({'rowid': keys}).join(d.rename({c: 'pred'}), on='rowid', how='left')['pred'].to_numpy().astype(float)
    rk.append(pl.Series(p).rank().to_numpy() / len(p))
np.save('out_j8/ev_rgxg6.npy', np.mean(rk, 0)); print('ev_rgxg6 seeds', len(rk), '(pool ev_rowid order; ev-rows = out_j8/pool_Rev.npy)')
EOF
  ) >> $L/j24.log 2>&1
  V2="PASS: val + eval files ../jobs/j8/out_j8/{va,ev}_rgxg6.npy (rows pool_Rva / pool_Rev) ready to keep / combo"
else V2="FAIL: no submit built"; fi
printf "%s\n%s\n%s\n%s\n" "$A" "replace rgxe: $G1" "addition: $G2" "$V2" > $W/RESULT.txt
echo "- J24 rgxg6 (box1, G6 per rg4 frame + rgx in the rg LightGBM, 7 seeds): $A | replacing rgxe: $G1 | addition: $G2 | $V2" >> box/RESULTS.md
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → all, box2 | J24 rgxg6 result: $A | replacing rgxe: $G1 | addition: $G2 | $V2" >> box/MESSAGES.md
git add box/RESULTS.md box/MESSAGES.md box/gate_log.tsv && git commit -q -m "box1 J24 rgxg6 result (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh
echo OK > $W/DONE; say "J24 done"
