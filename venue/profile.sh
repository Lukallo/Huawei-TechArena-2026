#!/usr/bin/env bash
# venue/profile.sh DATA_DIR: print a profile of every data file (python -m toolkit.load), saved to $WORK/logs/profile.txt.
set -u
. "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || { echo "usage: bash venue/profile.sh DATA_DIR"; exit 2; }
D="$(cd "$1" && pwd)" || exit 2
[ -w "$D" ] || echo "!! $D is read-only: CSV files cannot be cached (each is then reported as an error). Copy the data to \$WORK first."
T0=$(now)
cd "$REPO" && "$PY" -m toolkit.load "$D" 2>&1 | tee "$WORK/logs/profile.txt"
rc=${PIPESTATUS[0]}
echo "== profile: exit $rc in $(since $T0)s; saved $WORK/logs/profile.txt"
exit $rc
