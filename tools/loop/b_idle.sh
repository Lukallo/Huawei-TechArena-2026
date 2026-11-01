# Track B courtesy gate (coordinator, 31 Oct): before any Track B job > 2 GB, wait until no Track A driver is waiting
# (last line of logs_r6/driverN.out is "waiting:" within the last 4 min) and logs_r6/reserve/ is empty.
trackA_waiting() {
  local f l t now; now=$(date +%s)
  ls "$R6"/reserve/* >/dev/null 2>&1 && return 0
  for f in "$R6"/driver[0-9]*.out; do
    case "$f" in *.old.out) continue;; esac
    l=$(tail -n 1 "$f" 2>/dev/null); case "$l" in *"waiting:"*) ;; *) continue;; esac
    t=$(date -d "$(date +%F) ${l%% *}" +%s 2>/dev/null) || continue
    [ $(( now - t )) -lt 240 ] && return 0
  done
  return 1
}
run_b() { while trackA_waiting; do sleep 60; done; run "$@"; }
