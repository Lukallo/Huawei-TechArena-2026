#!/usr/bin/env bash
# venue/check.sh SUB [--limit S] [--data DIR] [--feedback FB.parquet] [--n-req N] [--no-importtime]
# Format check + timed dry run of SUB in a fresh process, from a copy of the folder. Prints CHECK PASS / WARN / FAIL.
# Gate: wall time (imports included) <= 0.5 x limit and an offer for every request. Details: venue/check.py.
set -u
. "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || { sed -n '2,4p' "$0"; exit 2; }
"$PY" "$REPO/venue/check.py" "$@"
