#!/usr/bin/env bash
# box2 R170 (rglgb@C3 + rggen@C3): the exact commands run on box2, 4 Nov ~10:05-10:50 UTC. Code = box/box2_r163.py (copied to job_r163/r163.py).
cd /home/dcvetkovic/work/perftest/job_r163; PY=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026/.venv/bin/python
# 1) gen fits + rg4 frames at score cut C3: train cuts C1 / C2 x {day, first} (R_DAYS=2: a C0 = T0 frame cannot be built), score frame C3 'val'
ARMS=d3 R_DAYS=2 $PY -u r163.py build 1737590400 > build_c3.log 2>&1
# 2) seed 0 binary LightGBM (T.PARAMS, 1200 rounds); asserts: train targets in [cut, C3) (r163.py:82), C3 rows disjoint from C4 val (:69),
#    differences vs box3_c3_rows only same-user same-second ties (:74)
R_DAYS=2 NT=90 $PY -u r163.py train 1737590400 d3 0 > train_c3.log 2>&1
# 3) map onto box3_c3_rows (a75a00e6) order: box/box2_r170_out.py
$PY box2_r170_out.py > r170_out.log 2>&1
