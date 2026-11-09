#!/usr/bin/env bash
# venue/bootstrap.sh: make a python env that can run every rung, then print a READY / NOT READY table.
#   bash venue/bootstrap.sh
# Idempotent: re-running reuses the venv and installs only what is missing.
# - venv at $VENUE_WORK/venv (default ~/venue_work/venv) with --system-site-packages, so the VM's torch/numpy are used.
# - missing packages: from a wheelhouse if one exists ($VENUE_WHEELHOUSE, ./wheelhouse, ~/wheelhouse, $VENUE_WORK/wheelhouse),
#   offline (--no-index), pinned by toolkit/requirements-venue.txt; else from PyPI unless VENUE_OFFLINE=1.
# - VENUE_PY=/path/to/python: skip the venv and use that python (Plan C).
# Exit 0 = READY (all required packages import), 1 = NOT READY.
set -u
. "$(dirname "$0")/common.sh"
T0=$(now)
REQ="$REPO/toolkit/requirements-venue.txt"
echo "== bootstrap: repo $REPO  work $WORK"

# 1) python env
if [ -n "${VENUE_PY:-}" ]; then
  echo "using VENUE_PY=$VENUE_PY (no venv)"
elif [ -x "$VENV/bin/python" ]; then
  echo "venv exists: $VENV (reused)"
  PY="$VENV/bin/python"
else
  BASE="${VENUE_BASE_PY:-$(command -v python3)}"
  echo "creating venv $VENV from $BASE ($($BASE --version 2>&1))"
  if ! "$BASE" -m venv --system-site-packages "$VENV" 2>"$WORK/logs/venv.err"; then
    echo "  venv with pip failed ($(tail -1 "$WORK/logs/venv.err")); retrying --without-pip"
    rm -rf "$VENV"
    "$BASE" -m venv --system-site-packages --without-pip "$VENV" || { echo "NOT READY: cannot create a venv."
      echo "  Plan C: VENUE_PY=$BASE bash venue/bootstrap.sh   (uses the system python directly)"; exit 1; }
  fi
  PY="$VENV/bin/python"
fi
echo "PY=$PY" > "$WORK/env.sh"
"$PY" -c "import sys; v=sys.version_info; print('python', sys.version.split()[0]); sys.exit(0 if v>=(3,10) else 1)" \
  || { echo "NOT READY: python >= 3.10 needed"; exit 1; }

# 2) which packages are missing (pip name, import name, required?)
PKGS="numpy:numpy:req scipy:scipy:req pandas:pandas:req polars:polars:req pyarrow:pyarrow:req lightgbm:lightgbm:req
scikit-learn:sklearn:opt xgboost:xgboost:opt catboost:catboost:opt faiss-gpu:faiss:opt torch:torch:vm"
check() {  # prints "pipname importname kind version-or-MISSING" per package
  for p in $PKGS; do
    IFS=: read -r pipn imp kind <<<"$p"
    v=$("$PY" -c "import $imp as m; print(getattr(m,'__version__','?'))" 2>/dev/null | tail -1)
    echo "$pipn $imp $kind ${v:-MISSING}"
  done
}
MISS_REQ=$(check | awk '$4=="MISSING" && $3=="req"{print $1}')
MISS_OPT=$(check | awk '$4=="MISSING" && $3=="opt"{print $1}')

# 3) install what is missing: required packages in one pip call, then each optional one on its own,
#    so one optional package that has no wheel here cannot block the required ones.
WH=""
for d in "${VENUE_WHEELHOUSE:-}" "$REPO/wheelhouse" "$PWD/wheelhouse" "$HOME/wheelhouse" "$WORK/wheelhouse"; do
  if [ -n "$d" ] && [ -d "$d" ] && ls "$d"/*.whl >/dev/null 2>&1; then WH="$d"; break; fi
done
specs() {  # pip names -> pinned specs from the requirements file where it pins them
  for m in "$@"; do
    s=$(grep -iE "^${m}([=<>!~ ]|$)" "$REQ" 2>/dev/null | sed 's/#.*//; s/ *$//' | head -1)
    echo "${s:-$m}"
  done
}
PIP_TIMEOUT="${VENUE_PIP_TIMEOUT:-300}"   # seconds per pip call: a slow mirror must not eat the 20-min setup slot
pip_install() {  # $1 = label, rest = specs
  local label="$1"; shift
  if [ -n "$WH" ]; then
    timeout "$PIP_TIMEOUT" "$PY" -m pip install -q --no-index --find-links "$WH" "$@" >> "$WORK/logs/pip.log" 2>&1
  else
    timeout "$PIP_TIMEOUT" "$PY" -m pip install -q "$@" >> "$WORK/logs/pip.log" 2>&1
  fi || { echo "   !! $label: install failed or timed out after ${PIP_TIMEOUT}s ($*): see $WORK/logs/pip.log"; return 1; }
  echo "   $label: installed $*"
}
if [ -n "$MISS_REQ$MISS_OPT" ]; then
  if ! "$PY" -m pip --version >/dev/null 2>&1; then
    echo "!! no pip in $PY: cannot install $MISS_REQ $MISS_OPT (Plan C in venue/README.md)"
  elif [ -z "$WH" ] && [ "${VENUE_OFFLINE:-0}" = "1" ]; then
    echo "VENUE_OFFLINE=1 and no wheelhouse: not installing" $MISS_REQ $MISS_OPT
  else
    : > "$WORK/logs/pip.log"
    if [ -n "$WH" ]; then echo "installing offline from wheelhouse $WH"; else echo "installing from PyPI (no wheelhouse found)"; fi
    [ -n "$MISS_REQ" ] && pip_install required $(specs $MISS_REQ)
    for m in $MISS_OPT; do pip_install optional $(specs "$m"); done
  fi
fi

# 4) table
echo
printf "%-14s %-10s %-14s %s\n" package kind version status
NOTREADY=0
while read -r pipn imp kind v; do
  if [ "$v" = "MISSING" ]; then
    if [ "$kind" = "req" ]; then st="NOT READY"; NOTREADY=1; else st="missing (optional: r0-r2/policy/learn/calibrate do not need it)"; fi
  else st="ok"; fi
  printf "%-14s %-10s %-14s %s\n" "$pipn" "$kind" "$v" "$st"
done < <(check)
GPU=$("$PY" -c "import torch;print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA')" 2>/dev/null | tail -1)
printf "%-14s %-10s %-14s %s\n" gpu info "-" "${GPU:-torch missing}"
# executables must run from the work dir (some boxes mount /tmp noexec)
printf '#!/bin/sh\necho ok\n' > "$WORK/tmp/exec_test.sh"; chmod +x "$WORK/tmp/exec_test.sh"
if [ "$("$WORK/tmp/exec_test.sh" 2>/dev/null)" = "ok" ]; then x=ok; else x="NOT READY (noexec: set VENUE_WORK elsewhere)"; NOTREADY=1; fi
printf "%-14s %-10s %-14s %s\n" workdir exec "-" "$x"
printf "%-14s %-10s %-14s %s\n" threads info "$N_THREADS" "N_THREADS (set N_THREADS=... to change)"
echo
if [ $NOTREADY = 0 ]; then
  echo "READY  (bootstrap $(since $T0)s)  PY=$PY"
else
  echo "NOT READY  (bootstrap $(since $T0)s): see the table. Plan B/C: venue/README.md"
fi
exit $NOTREADY
