#!/usr/bin/env bash
# venue_breaktests/run_quirks.sh VENUE_REPO QUIRKS_DIR [RUNGS...]   (laptop / box only, never the VM)
# For every quirk folder made by make_quirks.py: profile.sh, then run.sh RUNG (build + isolated check) per rung.
# One TSV row per (quirk, step): verdict, seconds, and the first error line. Verdicts:
#   PASS / WARN        check passed (a valid submission exists)
#   REFUSED            failed with a readable message and no Python traceback (acceptable for format errors)
#   TRACEBACK          failed with a Python traceback (not acceptable: Luka cannot act on it)
#   FAIL               check ran and failed
# Inherits VENUE_WORK / VENUE_PY / N_THREADS. Output: QUIRKS_DIR/results.tsv and QUIRKS_DIR/logs/.
set -u
V="$(cd "$1" && pwd)"; Q="$(cd "$2" && pwd)"; shift 2
RUNGS=("$@"); [ ${#RUNGS[@]} -gt 0 ] || RUNGS=(r0 r1 r2)
mkdir -p "$Q/logs" "$Q/subs"
OUT="$Q/results.tsv"
printf 'quirk\tstep\tverdict\tsec\tfirst_error\n' > "$OUT"
verdict() {  # rc log
  local rc=$1 log=$2
  if grep -q "^CHECK PASS" "$log"; then echo PASS; return; fi
  if grep -q "^CHECK WARN" "$log"; then echo WARN; return; fi
  if grep -q "^CHECK FAIL" "$log"; then echo FAIL; return; fi
  if grep -q "^Traceback" "$log"; then echo TRACEBACK; return; fi
  [ "$rc" = 0 ] && echo OK || echo REFUSED
}
firsterr() {
  grep -m1 -E "^[A-Za-z_.]*(Error|Exception)\b|^CHECK FAIL|^!!|refusing|SystemExit|no history" "$1" | cut -c1-160 | tr '\t' ' '
}
for d in "$Q"/q_*/; do
  q="$(basename "$d")"
  s=$SECONDS; bash "$V/venue/profile.sh" "$d" > "$Q/logs/${q}_profile.log" 2>&1; rc=$?
  printf '%s\tprofile\t%s\t%s\t%s\n' "$q" "$(verdict $rc "$Q/logs/${q}_profile.log")" $((SECONDS - s)) \
    "$(firsterr "$Q/logs/${q}_profile.log")" | tee -a "$OUT"
  for r in "${RUNGS[@]}"; do
    rm -rf "$Q/subs/${q}_$r" "$Q/subs/${q}_$r.prev"
    s=$SECONDS; bash "$V/venue/run.sh" "$r" "$d" "$Q/subs/${q}_$r" --limit 60 > "$Q/logs/${q}_$r.log" 2>&1; rc=$?
    printf '%s\t%s\t%s\t%s\t%s\n' "$q" "$r" "$(verdict $rc "$Q/logs/${q}_$r.log")" $((SECONDS - s)) \
      "$(firsterr "$Q/logs/${q}_$r.log")" | tee -a "$OUT"
  done
done
echo "== results: $OUT"
