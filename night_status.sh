#!/usr/bin/env bash
# Five-line status of the overnight run, cheap enough for a timed check-in.
cd "$(dirname "$0")"
drv=$(powershell -NoProfile -c "@(Get-CimInstance Win32_Process -Filter \"Name='bash.exe'\" | ? { \$_.CommandLine -match 'run_mnl_tsf|after_mnl_tsf' }).Count")
echo "time $(date +%H:%M) | run procs ${drv//[^0-9]/} (0 = dead) | python $(tasklist | grep -c '^python.exe')"
echo "last: $(tail -n 1 $(ls -t logs_pt2/mnl_tsf*.out | head -1))"
echo "net: $(ls -t logs_pt2/nn_*mnl_tsf* 2>/dev/null | head -1 | xargs -r tail -n 1 | cut -c1-90)"
ka=$(tr -dc 0-9 < logs_pt2/keepawake.pid 2>/dev/null)
echo "keep-awake: $(tasklist | grep -qE "^powershell.exe +$ka " && echo up || echo DOWN)"
[ -f logs_pt2/NIGHT_STATUS.txt ] && echo "DONE: $(head -n 1 logs_pt2/NIGHT_STATUS.txt)" || echo "not done"
