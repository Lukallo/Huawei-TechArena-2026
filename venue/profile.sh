#!/usr/bin/env bash
# venue/profile.sh DATA_DIR : profile every data file (python -m toolkit.load), saved to $WORK/logs/profile.txt.
# venue/profile.sh --vm     : first-login machine checks (readiness B5), saved to $WORK/logs/vm_check.txt:
#                             GPU (nvidia-smi), tmux (else nohup), disk, RAM, cores, python, torch/CUDA,
#                             internet (pip download, 10 s), /tmp noexec, clock and timezone. Changes nothing.
set -u
. "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || { sed -n '2,5p' "$0"; exit 2; }

if [ "$1" = "--vm" ]; then
  {
    line() { printf '%-12s %s\n' "$1" "$2"; }
    line host "$(hostname) $(uname -sr)"
    line os "$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}")"
    if command -v nvidia-smi >/dev/null 2>&1; then
      line gpu "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | head -2 | tr '\n' ';')"
      line cuda "$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)"
    else line gpu "NO nvidia-smi (no GPU, or driver missing)"; fi
    if command -v tmux >/dev/null 2>&1; then line tmux "$(tmux -V)"
    else line tmux "MISSING: run.sh --detach falls back to nohup; use 'nohup ... &' for long jobs"; fi
    line cores "$(ncores)"
    line ram "$(free -g 2>/dev/null | awk '/^Mem:/{print $2" GB total, "$7" GB available"}')"
    line disk "$(df -h "$HOME" | awk 'NR==2{print $4" free of "$2" on "$6}')  (work dir $WORK: $(df -h "$WORK" | awk 'NR==2{print $4" free"}'))"
    line python "$("$PY" -V 2>&1) at $PY; system python3: $(python3 -V 2>&1)"
    line torch "$("$PY" -c 'import torch;print(torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")' 2>&1 | tail -1)"
    PD="$WORK/tmp/pipdl"; rm -rf "$PD"
    if timeout 10 "$PY" -m pip download -q --no-deps -d "$PD" six >/dev/null 2>&1; then line internet "pip download OK (PyPI reachable)"
    else line internet "NO (pip download failed or >10 s): use the wheelhouse (Plan B)"; fi
    rm -rf "$PD"
    T=/tmp/.venue_exec_$$; printf '#!/bin/sh\necho ok\n' > "$T" && chmod +x "$T"
    if [ "$("$T" 2>/dev/null)" = ok ]; then line /tmp "exec ok"; else line /tmp "NOEXEC (fine: we use $WORK)"; fi
    rm -f "$T"
    line clock "UTC $(date -u '+%Y-%m-%d %H:%M:%S'); local $(date '+%H:%M:%S %Z (%z)')"
    command -v timedatectl >/dev/null 2>&1 && line ntp "$(timedatectl 2>/dev/null | sed -n 's/.*synchronized: *//p')"
    line user "$(id -un), home $HOME, work $WORK"
  } 2>&1 | tee "$WORK/logs/vm_check.txt"
  echo "== saved $WORK/logs/vm_check.txt"
  exit 0
fi

D="$(cd "$1" && pwd)" || exit 2
[ -w "$D" ] || echo "!! $D is read-only: CSV files cannot be cached (each is then reported as an error). Copy the data to \$WORK first."
T0=$(now)
cd "$REPO" && "$PY" -m toolkit.load "$D" 2>&1 | tee "$WORK/logs/profile.txt"
rc=${PIPESTATUS[0]}
# market-format checks: history depth (events per user, span) and the data quirks the rungs handle or refuse
H="$D/history.parquet"; [ -f "$H" ] || H="$D/public/history.parquet"
if [ -f "$H" ]; then
  "$PY" - "$H" "$(dirname "$H")/dev_requests.jsonl" <<'EOF' 2>&1 | tee -a "$WORK/logs/profile.txt"
import sys, os
sys.path.insert(0, os.path.join(os.environ.get("REPO_DIR", "."), "venue", "agents"))
import datanorm as dn
try:
    f = dn.inspect(sys.argv[1], sys.argv[2], depth=True)
except Exception as e:  # profiling must never crash the setup slot
    print(f"WARN cannot inspect {sys.argv[1]}: {type(e).__name__}: {e}")
    sys.exit(0)
print("== market-format checks (" + sys.argv[1] + ")")
print(dn.depth_line(f))
for ln in dn.warn_lines(f):
    print(ln)
print("label column: " + str(f.get("clicked_source")) + "; ids: user " + str(f.get("user_id_kind")) + ", item "
      + str(f.get("item_id_kind")))
EOF
fi
echo "== profile: exit $rc in $(since $T0)s; saved $WORK/logs/profile.txt"
exit $rc
