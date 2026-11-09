cd /home/dcvetkovic/work/perftest/job_r163; PY=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026/.venv/bin/python
# R171 rglgb@C6: the shipped rg4 recipe (3 cuts C3 / C4 / C5 x {day, first}, seed 0, 1200 rounds) with the current audited r163.py
R_DAYS=3 NT=48 $PY -u r163.py train 1737849600 d3 0 > train_c6_r171.log 2>&1 && $PY r171_out.py > r171_out.log 2>&1; echo "EXIT $?" > r171.done
