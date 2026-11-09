#!/usr/bin/env bash
# box2: JOB-magpie-28 (B2 between-event audit), loop-magpie@af6cfbb + box2 r_ts patch. Shipped set = box/final/kept_r7joint_refit.json.
cd "$(git rev-parse --show-toplevel)"
/usr/bin/time -v .venv/bin/python -u tools/loop/mg_b2_between.py --jobs 5 --kept box/final/kept_r7joint_refit.json \
  --work box/work/box2_b2 --out-md box/box2_b2_between.md > box/logs/box2_b2_between.log 2> box/logs/box2_b2_between.time
echo "EXIT $?" > box/logs/box2_b2_between.done
