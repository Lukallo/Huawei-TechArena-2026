#!/usr/bin/env bash
# venue/test_bootstrap.sh [TMP_DIR]: an external VENUE_PY is CHECK-ONLY unless VENUE_INSTALL_INTO_PY=1.
# A wrapper python pretends xgboost is missing and records every `-m pip install` instead of running it, so nothing is
# ever installed anywhere. Uses its own VENUE_WORK (never touches ~/venue_work/env.sh). Exit 0 = all cases PASS.
#   1. VENUE_PY set, VENUE_OFFLINE unset            -> no pip install call, the one-line "check only" note printed
#   2. VENUE_PY set + VENUE_INSTALL_INTO_PY=1       -> pip install IS attempted (and the line says it will install)
#   3. VENUE_PY set + VENUE_INSTALL_INTO_PY=1 + VENUE_OFFLINE=1 -> still nothing installed
#   4. no VENUE_PY, the VM torch venv exists (VENUE_TORCH_PY) -> that python, check only, nothing installed
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
T="${1:-${VENUE_WORK:-$HOME/venue_work}/test_bootstrap}"
REAL="${VENUE_PY:-$(command -v python3)}"
rm -rf "$T"; mkdir -p "$T/bin"
cat > "$T/bin/python" <<EOF
#!/usr/bin/env bash
if [ "\${1:-}" = -m ] && [ "\${2:-}" = pip ] && [ "\${3:-}" = install ]; then echo "\$*" >> "$T/pip_calls"; exit 1; fi
if [ "\${1:-}" = -m ] && [ "\${2:-}" = pip ]; then echo "pip 0 (fake)"; exit 0; fi
case "\${2:-}" in *"import xgboost"*) exit 1;; *urlopen*) exit 0;; esac   # xgboost "missing"; PyPI "up"
exec "$REAL" "\$@"
EOF
chmod +x "$T/bin/python"
FAILS=0
case_() {  # NAME EXPECT(none|some) GREP ENV...
  local name="$1" expect="$2" pat="$3"; shift 3
  rm -f "$T/pip_calls"
  env -u VENUE_OFFLINE -u VENUE_INSTALL_INTO_PY VENUE_WORK="$T/work_$name" VENUE_PY="$T/bin/python" \
    VENUE_WHEELHOUSE= VENUE_OPT_BUDGET=20 "$@" bash "$HERE/bootstrap.sh" > "$T/$name.log" 2>&1
  local n=0; [ -f "$T/pip_calls" ] && n=$(wc -l < "$T/pip_calls")
  local ok=1
  if [ "$expect" = none ]; then [ "$n" = 0 ] || ok=0; else [ "$n" -gt 0 ] || ok=0; fi
  grep -q "$pat" "$T/$name.log" || ok=0
  grep -q "^xgboost .*MISSING" "$T/$name.log" || ok=0
  if [ $ok = 1 ]; then echo "PASS $name (pip install calls: $n)"
  else echo "FAIL $name (pip install calls: $n, expected $expect; log $T/$name.log)"; sed 's/^/   | /' "$T/$name.log" | head -20
    FAILS=$((FAILS + 1)); fi
}
case_ external_py_check_only none "VENUE_PY is an external python: check only, installing nothing into it"
case_ install_into_py_opt_in some "VENUE_INSTALL_INTO_PY=1: missing packages WILL be pip-installed" VENUE_INSTALL_INTO_PY=1
case_ offline_wins none "not installing" VENUE_INSTALL_INTO_PY=1 VENUE_OFFLINE=1
case_ vm_torch_venv_check_only none "using the VM torch venv" VENUE_PY= VENUE_TORCH_PY="$T/bin/python" VENUE_INSTALL_INTO_PY=1
if [ $FAILS = 0 ]; then echo "test_bootstrap: 4/4 PASS"; exit 0; else echo "test_bootstrap: $FAILS of 4 FAILED"; exit 1; fi
