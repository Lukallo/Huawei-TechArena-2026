#!/usr/bin/env bash
# GPU smoke test: one unattended run of every GPU path we would otherwise first touch at the venue.
# Every step has its own timeout; a failing step is logged and the run moves on. Synthetic data only.
#
#   On the rented H100 (fresh nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04):  SETUP=1 bash toolkit/gpu_smoke/run_all.sh
#   CPU dry run on muthur (existing venv):  PY=~/work/nesto/huawei/venv312/bin/python SCALE=small bash toolkit/gpu_smoke/run_all.sh
#
# Output in $OUT (default ./gpu_smoke_out): results.jsonl (one record per step), run.log, step logs, DONE.
# Hard stop after MAX_S seconds (default 7200): remaining steps are skipped, DONE is still written.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT="${OUT:-$ROOT/gpu_smoke_out}"; mkdir -p "$OUT"
MAX_S="${MAX_S:-7200}"; T0=$(date +%s)
SCALE="${SCALE:-full}"
if [ "$SCALE" = small ]; then
  GB_ROWS=200000; FAISS_N=200000; INF_USERS=10000; SYN_USERS=3000; SYN_ITEMS=2000; EPOCHS=2
else
  GB_ROWS=2000000; FAISS_N=1000000; INF_USERS=100000; SYN_USERS=30000; SYN_ITEMS=20000; EPOCHS=5
fi
# Run-2 overrides (defaults = run 1): sizes, GBDT libs, SASRec sizes, and STEPS (space-separated list; empty = all)
GB_ROWS="${GB_ROWS_OVERRIDE:-$GB_ROWS}"; GB_FEATS="${GB_FEATS:-120}"; GB_LIBS="${GB_LIBS:-lgb,xgb,cat}"; GB_DEVICES="${GB_DEVICES:-}"
SR_SIZES="${SR_SIZES:-}"   # e.g. "128:50 256:100" = d:maxlen extra fp32 SASRec runs
STEPS="${STEPS:-}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
exec > >(tee -a "$OUT/run.log") 2>&1
echo "gpu_smoke start $(date -u +%FT%TZ) root=$ROOT scale=$SCALE max_s=$MAX_S commit=$(git rev-parse --short HEAD 2>/dev/null || echo none)"

# step NAME TIMEOUT_S CMD...: runs CMD with a timeout, appends one JSON record to results.jsonl.
step() {
  local name="$1" tmo="$2"; shift 2
  if [ -n "$STEPS" ] && ! [[ " $STEPS " == *" ${name%%_[0-9]*} "* || " $STEPS " == *" $name "* ]]; then return; fi
  local left=$(( MAX_S - ($(date +%s) - T0) ))
  if [ "$left" -le 30 ]; then
    echo "{\"step\":\"$name\",\"status\":\"skipped_deadline\"}" >> "$OUT/results.jsonl"; echo "== $name: SKIPPED (deadline)"; return
  fi
  [ "$tmo" -gt "$left" ] && tmo=$left
  echo "== $name (timeout ${tmo}s) $(date -u +%T)"
  local t=$(date +%s)
  timeout --kill-after=20 "$tmo" "$@" > "$OUT/$name.log" 2>&1; local rc=$?
  local dt=$(( $(date +%s) - t ))
  tail -n 25 "$OUT/$name.log"
  local res; res=$(grep '^RESULT ' "$OUT/$name.log" | tail -1 | cut -c8-); [ -z "$res" ] && res=null
  local status=ok; [ $rc -eq 124 ] || [ $rc -eq 137 ] && status=timeout; [ $rc -ne 0 ] && [ "$status" = ok ] && status=fail
  local tailj='""'; [ -n "$PY_SYS" ] && tailj=$(tail -n 8 "$OUT/$name.log" | "$PY_SYS" -c 'import json,sys; print(json.dumps(sys.stdin.read()[-1500:]))')
  echo "{\"step\":\"$name\",\"status\":\"$status\",\"rc\":$rc,\"wall_s\":$dt,\"result\":$res,\"tail\":$tailj}" >> "$OUT/results.jsonl"
  echo "== $name: $status rc=$rc ${dt}s"
}
PY_SYS="$(command -v python3)"

# ---------------------------------------------------------------- 0. setup (rented box only)
if [ "${SETUP:-0}" = 1 ]; then
  export EXPECT_GPU=1      # on the rented box, "no CUDA" makes every GPU step FAIL instead of passing on CPU
  step apt 900 bash -c 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq python3-venv python3-pip python3-dev cmake build-essential git >/dev/null && python3 --version'
  PY_SYS="$(command -v python3)"
  python3 -m venv /opt/venv; PY=/opt/venv/bin/python
  step pip_torch 900 "$PY" -m pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
  step pip_venue 900 "$PY" -m pip install -q -r toolkit/gpu_smoke/requirements.txt
fi
PY="${PY:-python3}"
echo "python: $PY"

# ---------------------------------------------------------------- 1-5. checks
step env       300  "$PY" toolkit/gpu_smoke/bench.py env
step faiss     600  "$PY" toolkit/gpu_smoke/bench.py faiss --n "$FAISS_N"
step gbdt      2400 "$PY" toolkit/gpu_smoke/bench.py gbdt --rows "$GB_ROWS" --feats "$GB_FEATS" --libs "$GB_LIBS" --devices "$GB_DEVICES"
step selftest  300  "$PY" toolkit/gpu_smoke/bench.py selftest
step sasrec_smoke 300 "$PY" phase2/sasrec/test_sasrec.py --smoke
step synth     900  "$PY" make_synth.py --out "$OUT/synth" --users "$SYN_USERS" --items "$SYN_ITEMS"
step sasrec_fp32 1200 "$PY" phase2/sasrec/test_sasrec.py --data "$OUT/synth" --epochs "$EPOCHS" --budget 900 --boot 50 --no-exposure-ablation --verbose
step sasrec_bf16 1200 "$PY" phase2/sasrec/test_sasrec.py --data "$OUT/synth" --epochs "$EPOCHS" --budget 900 --boot 50 --no-exposure-ablation --amp bf16 --verbose
for sz in $SR_SIZES; do
  step "sasrec_d${sz%%:*}" 1500 "$PY" phase2/sasrec/test_sasrec.py --data "$OUT/synth" --epochs "$EPOCHS" --budget 1200 --boot 50 \
    --no-exposure-ablation --verbose --d "${sz%%:*}" --maxlen "${sz##*:}"
done
step slatenet  600  "$PY" toolkit/test_slatenet.py
step infer     900  "$PY" toolkit/gpu_smoke/bench.py infer --users "$INF_USERS"

# ---------------------------------------------------------------- 6. LightGBM CUDA build (rented box only; last, it replaces the wheel)
if [ "${SETUP:-0}" = 1 ]; then
  step lgb_cuda_build 1200 "$PY" -m pip install -q --force-reinstall --no-deps --no-binary lightgbm lightgbm==4.7.0 --config-settings=cmake.define.USE_CUDA=ON --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=90
  step gbdt_lgbcuda 900 "$PY" toolkit/gpu_smoke/bench.py gbdt --rows "$GB_ROWS" --libs lgb
fi

echo "gpu_smoke done $(date -u +%FT%TZ) total $(( $(date +%s) - T0 ))s"
touch "$OUT/DONE"
