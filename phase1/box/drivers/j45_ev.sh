#!/usr/bin/env bash
# J45 eval side: wait for the 7 submit seeds, rank-mean map to pool ev_rowid order, upload box1_rgxg6rare_{ev,Rev}.npy, post.
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; J8=/home/dcvetkovic/work/nesto/jobs/j8; cd $R
until [ $(ls $J8/data/rg/repo/submission_rgxg6rare_s*.csv 2>/dev/null | wc -l) -ge 7 ] && ! pgrep -f 'r7_rg_lgbx.py --mode submit --seeds . --extra rgxg6rare' >/dev/null; do sleep 30; done
( cd $J8 && .venv/bin/python - <<'PY'
import glob, numpy as np, polars as pl
P = np.load('pool_r6_rg.npz'); keys = P['ev_rowid'].astype(str); rk = []
for f in sorted(glob.glob('data/rg/repo/submission_rgxg6rare_s*.csv')):
    d = pl.read_csv(f, schema_overrides={'rowid': pl.String}); c = [x for x in d.columns if x != 'rowid'][0]
    p = pl.DataFrame({'rowid': keys}).join(d.rename({c: 'pred'}), on='rowid', how='left')['pred'].to_numpy().astype(float)
    assert not np.isnan(p).any(), f; rk.append(pl.Series(p).rank().to_numpy() / len(p))
np.save('out_j8/ev_rgxg6rare.npy', np.mean(rk, 0)); print('ev seeds', len(rk))
PY
) > box/logs/j45_ev.log 2>&1
S=/tmp/claude-1640962601/-home-dcvetkovic-work-nesto/03422b92-c693-4c0b-9311-6e4e9807552c/scratchpad
cp $J8/out_j8/ev_rgxg6rare.npy $S/box1_rgxg6rare_ev.npy; cp $J8/out_j8/pool_Rev.npy $S/box1_rgxg6rare_Rev.npy
for f in ev Rev; do .venv/bin/python box/ghrel.py upload box-results $S/box1_rgxg6rare_$f.npy; done
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → box2, laptop | J45 eval side up: box1_rgxg6rare_ev.npy (7-seed rank-mean, pool ev_rowid order) + box1_rgxg6rare_Rev.npy (eval.npz row indices). $(tail -1 box/logs/j45_ev.log)" >> box/MESSAGES.md
git add box/MESSAGES.md && git commit -q -m "msg: box1 J45 eval side (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh
