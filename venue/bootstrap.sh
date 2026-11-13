#!/usr/bin/env bash
# venue/bootstrap.sh: make a python env that can run every rung, then print a READY / NOT READY table.
# On the VM (/opt/techarena/venvs/torch exists): CHECK ONLY in that venv (the scoring image): versions + READY.
#   bash venue/bootstrap.sh
# Idempotent: re-running reuses the venv and installs only what is missing.
# - venv at $VENUE_WORK/venv (default ~/venue_work/venv) with --system-site-packages, so the VM's torch/numpy are used.
# - missing packages, one per pip call, pinned by toolkit/requirements-venue.txt: from a wheelhouse if one exists
#   ($VENUE_WHEELHOUSE, ./wheelhouse, ~/wheelhouse, $VENUE_WORK/wheelhouse), else / then from PyPI if it answers.
#   VENUE_OFFLINE=1 = check only, install nothing.
# - VENUE_PY=/path/to/python: skip the venv and use that python (Plan C). CHECK-ONLY by default: nothing is
#   pip-installed into an external python unless VENUE_INSTALL_INTO_PY=1 is set as well (then wheelhouse / PyPI as above).
# Exit 0 = READY (all required packages import), 1 = NOT READY.
set -u
. "$(dirname "$0")/common.sh"
T0=$(now)
REQ="$REPO/toolkit/requirements-venue.txt"
echo "== bootstrap: repo $REPO  work $WORK"

# 1) python env. On the VM: the image's torch venv (the scoring environment): CHECK ONLY, nothing is installed
if [ -z "${VENUE_PY:-}" ] && [ -x "$TORCH_PY" ]; then
  PY="$TORCH_PY"
  VENUE_OFFLINE=1
  echo "using the VM torch venv $TORCH_PY (= the scoring image): check only, installing nothing"
  "$PY" -c "import sys, numpy, lightgbm; print('  python', sys.version.split()[0], ' numpy', numpy.__version__,
' lightgbm', lightgbm.__version__)" 2>&1 | tail -1
elif [ -n "${VENUE_PY:-}" ]; then
  echo "using VENUE_PY=$VENUE_PY (no venv)"
  if [ "${VENUE_INSTALL_INTO_PY:-0}" = "1" ]; then
    echo "VENUE_INSTALL_INTO_PY=1: missing packages WILL be pip-installed into $VENUE_PY"
  else
    VENUE_OFFLINE=1
    echo "VENUE_PY is an external python: check only, installing nothing into it (VENUE_INSTALL_INTO_PY=1 to install)"
  fi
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

# 3) install what is missing, ONE PACKAGE PER PIP CALL (one missing wheel cannot block the others):
#    wheelhouse first (offline, --no-index); if that fails and PyPI answers within 5 s, PyPI.
#    VENUE_OFFLINE=1: install nothing at all (check only). Required: up to VENUE_PIP_TIMEOUT s (300) each.
#    Optional: all together at most VENUE_OPT_BUDGET s (120), then skipped.
WH=""
for d in "${VENUE_WHEELHOUSE:-}" "$REPO/wheelhouse" "$PWD/wheelhouse" "$HOME/wheelhouse" "$WORK/wheelhouse"; do
  if [ -n "$d" ] && [ -d "$d" ] && ls "$d"/*.whl >/dev/null 2>&1; then WH="$d"; break; fi
done
spec() {  # pip name -> pinned spec from the requirements file where it pins it
  local s; s=$(grep -iE "^${1}([=<>!~ ]|$)" "$REQ" 2>/dev/null | sed 's/#.*//; s/ *$//' | head -1)
  echo "${s:-$1}"
}
PIP_TIMEOUT="${VENUE_PIP_TIMEOUT:-300}"
OPT_BUDGET="${VENUE_OPT_BUDGET:-120}"
NET=""
net_up() {  # cached: does PyPI answer within 5 s?
  if [ -z "$NET" ]; then
    if timeout 6 "$PY" -c "import urllib.request as u; u.urlopen('https://pypi.org/simple/pip/', timeout=5)" >/dev/null 2>&1
    then NET=1; else NET=0; fi
  fi
  [ "$NET" = 1 ]
}
pip_one() {  # $1 = label, $2 = spec, $3 = timeout s
  local label="$1" s="$2" to="$3"
  if [ -n "$WH" ] && timeout "$to" "$PY" -m pip install -q --no-index --find-links "$WH" "$s" >> "$WORK/logs/pip.log" 2>&1; then
    echo "   $label: installed $s (wheelhouse)"; return 0
  fi
  if net_up && timeout "$to" "$PY" -m pip install -q "$s" >> "$WORK/logs/pip.log" 2>&1; then
    echo "   $label: installed $s (PyPI${WH:+, not in the wheelhouse})"; return 0
  fi
  echo "   !! $label: $s not installed (wheelhouse: ${WH:-none}; PyPI: $(net_up && echo reachable || echo unreachable); limit ${to}s): see $WORK/logs/pip.log"
  return 1
}
if [ -n "$MISS_REQ$MISS_OPT" ]; then
  if [ "${VENUE_OFFLINE:-0}" = "1" ]; then
    echo "check only (VENUE_OFFLINE=1${VENUE_PY:+ or external VENUE_PY}): not installing" $MISS_REQ $MISS_OPT
  elif ! "$PY" -m pip --version >/dev/null 2>&1; then
    echo "!! no pip in $PY: cannot install $MISS_REQ $MISS_OPT (Plan C in venue/README.md)"
  else
    : > "$WORK/logs/pip.log"
    echo "installing missing packages (wheelhouse: ${WH:-none})"
    for m in $MISS_REQ; do pip_one required "$(spec "$m")" "$PIP_TIMEOUT"; done
    TOPT=$(date +%s)
    for m in $MISS_OPT; do
      left=$(( OPT_BUDGET - ($(date +%s) - TOPT) ))
      if [ "$left" -le 5 ]; then echo "   optional: budget ${OPT_BUDGET}s used up, skipping $m"; continue; fi
      pip_one optional "$(spec "$m")" "$left"
    done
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
