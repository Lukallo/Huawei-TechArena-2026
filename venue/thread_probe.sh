#!/usr/bin/env bash
# venue/thread_probe.sh PATTERN -- CMD...: run CMD, sample every 50 ms the OS thread count (/proc/<pid>/task) of each
# process whose command line matches PATTERN (pgrep -f), print "max_threads N" and exit with CMD's exit code.
# Used by test_e2e.sh to prove N_THREADS=1 really caps every thread pool (polars / rayon / OpenMP / BLAS).
set -u
PAT="$1"; shift; [ "$1" = "--" ] && shift
"$@" & pid=$!
max=0
while kill -0 "$pid" 2>/dev/null; do
  for p in $(pgrep -f "$PAT" 2>/dev/null); do
    n=$(ls "/proc/$p/task" 2>/dev/null | wc -l)
    [ "$n" -gt "$max" ] && max=$n
  done
  sleep 0.05
done
wait "$pid"; rc=$?
echo "max_threads $max"
exit $rc
