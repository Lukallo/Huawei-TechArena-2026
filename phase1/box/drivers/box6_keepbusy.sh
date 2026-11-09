#!/usr/bin/env bash
# box6 keep-busy supervisor: while load < 70, launch the next queued R136 twin seed; never leaves the box idle.
cd "$(git rev-parse --show-toplevel)" || exit 1
Q=box/logs/box6_keepbusy.queue
mkdir -p box/work box/logs
if [ ! -f "$Q" ]; then
  { for s in $(seq 8 20); do echo "state:$s"; done
    for s in $(seq 26 40); do echo "quality:$s"; done
  } > "$Q"
fi
while :; do
  L=$(cut -d. -f1 /proc/loadavg)
  if [ "$L" -lt 85 ] && [ -s "$Q" ]; then
    JOB=$(head -1 "$Q"); sed -i '1d' "$Q"
    KIND=${JOB%%:*}; SEED=${JOB##*:}
    if [ "$KIND" = state ]; then
      mkdir -p box/work/twin6s_s$SEED
      TWIN_OUT=box/work/twin6s_s$SEED TWIN_QS=.23 TWIN_QRHO=.12 TWIN_SEED=$SEED TWIN_STATE=1 TWIN_LAM=.12 TWIN_EMPTY=0 TWIN_DC=2 TWIN_DS=.2 OMP_NUM_THREADS=4 nohup .venv/bin/python -u box/box6_twin6s.py > box/logs/box6_twin6s_s$SEED.log 2>&1 &
    else
      mkdir -p box/work/twin6q_s$SEED
      TWIN_OUT=box/work/twin6q_s$SEED TWIN_QS=.23 TWIN_QRHO=.12 TWIN_SEED=$SEED OMP_NUM_THREADS=4 nohup .venv/bin/python -u box/box6_twin6.py > box/logs/box6_twin6q_s$SEED.log 2>&1 &
    fi
    echo "$(date -u +'%H:%M:%S') launched $JOB at load $L" >> box/logs/box6_keepbusy.log
  fi
  sleep 30
done
