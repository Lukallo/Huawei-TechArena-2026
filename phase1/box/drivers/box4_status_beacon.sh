#!/usr/bin/env bash
# box4 copy: identical except ps lists only this user's processes (-u $USER): box4 is a shared server, so other users' command lines are never uploaded.
# Status beacon for the dashboard: every INT s (default 60), upload box/logs/<BOX>.json (load, cores, RAM, disk, python jobs, top
# processes) as an asset of release `box-status` (overwritten, no commits).
#   BOX=box1 nohup bash box/drivers/status_beacon.sh > box/logs/beacon.out 2>&1 &
cd "$(git rev-parse --show-toplevel)"; PY=.venv/bin/python; [ -x "$PY" ] || PY=python3
BOX=${BOX:?set BOX=boxN}; mkdir -p box/logs; F=box/logs/$BOX.json
while :; do
  $PY - "$BOX" "$F" <<'EOF'
import json, os, shutil, subprocess, sys, time
box, out = sys.argv[1], sys.argv[2]
l1, l5, l15 = os.getloadavg(); cores = os.cpu_count()
mem = {}
for line in open("/proc/meminfo"):
    k, v = line.split(":"); mem[k] = int(v.split()[0]) * 1024
du = shutil.disk_usage(".")
ps = subprocess.run(["ps", "-u", os.environ.get("USER", ""), "-o", "pcpu,rss,etime,args", "--sort=-pcpu"], capture_output=True, text=True).stdout.splitlines()[1:]
top = []
for p in ps[:6]:
    f = p.split(None, 3)
    if len(f) == 4 and float(f[0]) > 5:
        top.append({"cpu": float(f[0]), "rss_gb": round(int(f[1]) / 1048576, 1), "etime": f[2], "cmd": f[3][:110]})
npy = sum(1 for p in ps if "python" in p)
json.dump({"box": box, "t": int(time.time()), "cores": cores, "load1": l1, "load5": l5, "load15": l15,
           "mem_total_gb": round(mem["MemTotal"] / 2**30, 1), "mem_avail_gb": round(mem["MemAvailable"] / 2**30, 1),
           "disk_free_gb": round(du.free / 2**30), "python_procs": npy, "top": top}, open(out, "w"))
EOF
  cp "$F" "/tmp/$BOX.json" 2>/dev/null; $PY box/ghrel.py upload box-status "$F" > /dev/null 2>&1 || echo "$(date +%T) upload failed"
  sleep "${INT:-60}"
done
