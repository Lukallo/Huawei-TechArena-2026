#!/usr/bin/env bash
# rggeng6 finals (laptop 3 Nov): box/rggen_g6.py val + submit seeds 0-6, rank-mean maps -> box1_rggeng6_{va,Rva,ev,Rev}.npy
# on box-results, post. Marker box/work/j24c/FINAL_DONE
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; J8=/home/dcvetkovic/work/nesto/jobs/j8; cd $R; L=box/logs; PY=$R/.venv/bin/python
for s in 0 1 2 3 4 5 6; do
  [ -f $J8/data/rg/repo/data/feat/rggeng6_val_s$s.parquet ] || $PY -u box/rggen_g6.py val $s > $L/j24c_val_s$s.log 2>&1 &
  $PY -u box/rggen_g6.py submit $s > $L/j24c_sub_s$s.log 2>&1 &
done; wait
( cd $J8 && .venv/bin/python - <<'PY'
import glob, numpy as np, polars as pl
P = np.load('pool_r6_rg.npz'); E = np.load('data/eval.npz')
rid = pl.scan_csv('data/rg/repo/train.csv', schema_overrides={'rowid': pl.String}).select('rowid').collect(engine='streaming')['rowid'].to_numpy()
def bag(pat, keys):
    rk = []
    for f in sorted(glob.glob(pat)):
        d = pl.read_parquet(f).with_columns(pl.col('rowid').cast(pl.String))
        p = pl.DataFrame({'rowid': keys}).join(d, on='rowid', how='left')['pred'].to_numpy().astype(float)
        print(f, 'missing', int(np.isnan(p).sum())); p = np.nan_to_num(p, nan=np.nanmean(p)); rk.append(pl.Series(p).rank().to_numpy() / len(p))
    return np.mean(rk, 0), len(rk)
va, nv = bag('data/rg/repo/data/feat/rggeng6_val_s*.parquet', rid[P['va_rowidx']].astype(str))
ev, ne = bag('data/rg/repo/data/feat/rggeng6_submit_s*.parquet', P['ev_rowid'].astype(str))
np.save('out_j8/va_rggeng6_7.npy', va); np.save('out_j8/ev_rggeng6_7.npy', ev); print('seeds val', nv, 'eval', ne)
PY
) > $L/j24c_final_map.log 2>&1
S=/tmp/claude-1640962601/-home-dcvetkovic-work-nesto/03422b92-c693-4c0b-9311-6e4e9807552c/scratchpad; O=$J8/out_j8
cp $O/va_rggeng6_7.npy $S/box1_rggeng6_va.npy; cp $O/pool_Rva.npy $S/box1_rggeng6_Rva.npy; cp $O/ev_rggeng6_7.npy $S/box1_rggeng6_ev.npy; cp $O/pool_Rev.npy $S/box1_rggeng6_Rev.npy
for f in va Rva ev Rev; do $PY box/ghrel.py upload box-results $S/box1_rggeng6_$f.npy; done
$PY box/gate.py gate --name rggeng6_7 --val $O/va_rggeng6_7.npy --val-rows $O/pool_Rva.npy > box/work/j24c/gate_7.txt 2>&1
A=$(grep alone box/work/j24c/gate_7.txt); G=$(grep '^GATE' box/work/j24c/gate_7.txt); M=$(tail -1 $L/j24c_final_map.log)
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → laptop, box2 | rggeng6 finals up on box-results: box1_rggeng6_{va,Rva,ev,Rev}.npy (7-seed rank-mean; va pool va_rowidx order, ev pool ev_rowid order, Rev = eval.npz row indices; $M). 7-seed gate vs pool + kept: $A | $G" >> box/MESSAGES.md
echo "- rggeng6 7-seed finals (box1): $A | $G; files box1_rggeng6_* on box-results" >> box/RESULTS.md
git add box/MESSAGES.md box/RESULTS.md && git commit -q -m "box1: rggeng6 finals (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh; touch box/work/j24c/FINAL_DONE
