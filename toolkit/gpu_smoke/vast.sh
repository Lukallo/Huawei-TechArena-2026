#!/usr/bin/env bash
# Rent one H100 on Vast, run toolkit/gpu_smoke/run_all.sh on it, copy the results back, DESTROY the instance.
# Run on muthur from the repo root, INSIDE TMUX (so a dropped terminal can't kill the destroy path):
#     tmux new -s gpusmoke 'bash toolkit/gpu_smoke/vast.sh --dry-run; bash'     (search only, creates nothing)
#     tmux new -s gpusmoke 'bash toolkit/gpu_smoke/vast.sh; bash'               (the paid run)
# Needs: VAST_API_KEY in ~/.config/ops/.env (never printed), `vastai` CLI 1.11 (pip install vastai==1.11.0), ssh, scp.
# Money guards: price ceiling MAX_DPH ($/h, default 3.00); remote run capped at RUN_S (2 h); the instance is destroyed
# on any exit (trap, verified by re-reading its status) AND by an independent background killer at HARD_S (2 h 20 min).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
MAX_DPH="${MAX_DPH:-3.00}"; HARD_S="${HARD_S:-8400}"; RUN_S="${RUN_S:-7200}"
POLL_S="${POLL_S:-60}"; WAIT_S="${WAIT_S:-10}"   # test knobs only
IMAGE="${IMAGE:-nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04}"
STAMP="$(date -u +%Y%m%d_%H%M%S)"; LABEL="gpu-smoke-$STAMP"
OUT="${OUT:-$ROOT/gpu_smoke_vast_$STAMP}"; mkdir -p "$OUT"
LOG="$OUT/vast.log"; exec > >(tee -a "$LOG") 2>&1
KEYF="$HOME/.ssh/vast_ed25519"

# ---- API key: from the env file into vastai's key file (mode 600); never on a command line, never echoed.
set +x
command -v vastai >/dev/null || { echo "ABORT: vastai CLI missing (pip install vastai==1.11.0)"; exit 2; }
for t in ssh scp ssh-keygen tar python3 timeout setsid nohup; do
  command -v "$t" >/dev/null || { echo "ABORT: required tool '$t' missing on this machine"; exit 2; }
done
KEY="${VAST_API_KEY:-}"
if [ -z "$KEY" ] && [ -f "$HOME/.config/ops/.env" ]; then
  KEY="$( (grep -E '^VAST_API_KEY=' "$HOME/.config/ops/.env" || true) | tail -1 | cut -d= -f2- | tr -d '"'"'"' \r')"
fi
[ -n "$KEY" ] || { echo "ABORT: VAST_API_KEY not found in ~/.config/ops/.env"; exit 2; }
( umask 077; mkdir -p "$HOME/.config/vastai"; printf '%s' "$KEY" > "$HOME/.config/vastai/vast_api_key" )
unset KEY VAST_API_KEY
# vastai exits 0 even on HTTP errors, so check the payload: a valid key returns the user record with an id.
vastai show user --raw 2>/dev/null | python3 -c "
import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(1)
sys.exit(0 if isinstance(d, dict) and d.get('id') and not d.get('error') else 1)" \
  || { echo "ABORT: Vast API key rejected (vastai show user)"; exit 2; }
CREDIT="$(vastai show user --raw 2>/dev/null | python3 -c "import json,sys; print(round(json.load(sys.stdin).get('credit') or 0,2))" 2>/dev/null || echo '?')"
echo "Vast credit: \$$CREDIT"

# ---- 1. pick the offer
Q="gpu_name=H100_SXM num_gpus=1 verified=true rentable=true reliability>0.98 cuda_vers>=13.2 disk_space>=80 inet_down>=300 cpu_cores_effective>=16"
vastai search offers "$Q" -o 'dph_total' --raw > "$OUT/offers.json"
read -r OFFER DPH CUDA REL CORES < <(python3 - "$OUT/offers.json" <<'EOF'
import json, sys
try:
    o = json.load(open(sys.argv[1]))
except Exception:
    o = []
if not o:
    print("none 0 0 0 0"); sys.exit()
b = o[0]
print(b["id"], round(b["dph_total"], 3), b.get("cuda_max_good"), round(b.get("reliability2", b.get("reliability", 0)) or 0, 4),
      b.get("cpu_cores_effective"))
EOF
)
echo "best offer: id=$OFFER \$/h=$DPH cuda_max=$CUDA reliability=$REL cores=$CORES"
[ "$OFFER" = none ] && { echo "ABORT: no offer matches"; exit 3; }
python3 -c "import sys; sys.exit(0 if float('$DPH') <= float('$MAX_DPH') else 1)" || { echo "ABORT: \$$DPH/h > ceiling \$$MAX_DPH/h"; exit 3; }
echo "expected cost ~\$$(python3 -c "print(round($DPH*(RUN_S:=$RUN_S)/3600+$DPH*0.25,2))"); worst case \$$(python3 -c "print(round($DPH*$HARD_S/3600,2))") (hard kill at ${HARD_S}s)"
if [ $DRY = 1 ]; then echo "DRY RUN: nothing created."; exit 0; fi

# ---- 2. destroy machinery, armed BEFORE create
IID=""; T0=$(date +%s)
find_iid() {   # instance id by label, in case create succeeded but its output was lost
  vastai show instances --raw 2>/dev/null | python3 -c "
import json,sys
try: d=json.load(sys.stdin)
except Exception: d=[]
d = d.get('instances', d) if isinstance(d, dict) else d
print(' '.join(str(i['id']) for i in (d or []) if i.get('label') == '$LABEL'))" || true
}
gone() {       # true once the instance no longer exists
  vastai show instance "$1" --raw 2>/dev/null | python3 -c "
import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(1)
d = d.get('instances', d) if isinstance(d, dict) and 'instances' in d else d
sys.exit(0 if not d or (isinstance(d, dict) and not d.get('id')) else 1)"
}
destroy() {
  trap '' PIPE HUP INT TERM; exec >> "$LOG" 2>&1
  local ids="$IID"; [ -z "$ids" ] && ids="$(find_iid)"
  for id in $ids; do
    for i in $(seq 1 10); do
      vastai destroy instance -y "$id" || true
      sleep 5
      if gone "$id"; then echo "DESTROYED $id"; break; fi
      [ "$i" = 10 ] && echo "!!!!! WARNING: instance $id may STILL BE RUNNING: destroy it at https://cloud.vast.ai/instances/ !!!!!"
    done
  done
  echo "elapsed $(( $(date +%s) - T0 ))s, est. cost \$$(python3 -c "print(round($DPH*($(date +%s)-$T0)/3600,2))")"
}
trap destroy EXIT

# ---- 3. create
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
[ -f "$KEYF" ] || ssh-keygen -q -t ed25519 -N '' -f "$KEYF" -C gpu-smoke
[ -f "$KEYF.pub" ] || { echo "ABORT: could not create ssh key $KEYF"; exit 4; }
vastai create ssh-key "$(cat "$KEYF.pub")" >/dev/null 2>&1 || true   # already registered: harmless
vastai create instance "$OFFER" --image "$IMAGE" --disk 80 --ssh --direct --cancel-unavail --label "$LABEL" --raw \
  > "$OUT/create.json" || true
IID="$(python3 -c "
import json
try: d=json.load(open('$OUT/create.json')); print(d.get('new_contract') or '')
except Exception: print('')")"
[ -z "$IID" ] && IID="$(find_iid)"
[ -n "$IID" ] || { echo "ABORT: create failed: $(cat "$OUT/create.json")"; exit 4; }
echo "$IID" > "$OUT/instance_id"; echo "created instance $IID ($LABEL) at $(date -u +%T)"
vastai attach ssh "$IID" "$(cat "$KEYF.pub")" >/dev/null 2>&1 || true
nohup setsid bash -c "sleep $HARD_S; for i in \$(seq 1 10); do vastai destroy instance -y $IID; sleep 30; \
  vastai show instance $IID --raw 2>/dev/null | grep -q '\"id\"' || break; done" > "$OUT/hard_killer.log" 2>&1 < /dev/null &
echo "hard killer armed: destroys $IID at +${HARD_S}s regardless"

# ---- 4. wait for ssh (max 15 min)
SSH=""; ST=none
for i in $(seq 1 90); do
  vastai show instance "$IID" --raw > "$OUT/show.json" 2>/dev/null || true
  ST="$(python3 -c "
import json
try: print(json.load(open('$OUT/show.json')).get('actual_status') or 'none')
except Exception: print('none')")"
  # vastai's own resolver: direct port 22 if mapped, else the ssh proxy host/port
  URL="$(vastai ssh-url "$IID" 2>/dev/null | grep -o 'root@[^ ]*' | head -1 || true)"
  HOST="none"; PORT="none"
  if [ -n "$URL" ]; then HOST="${URL#root@}"; HOST="${HOST%%:*}"; PORT="${URL##*:}"; fi
  if [ "$ST" = running ] && [ "$HOST" != none ] && [ "$PORT" != none ]; then
    if ssh -i "$KEYF" -p "$PORT" -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes "root@$HOST" true 2>/dev/null; then
      SSH="ssh -i $KEYF -p $PORT -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 root@$HOST"
      SCP="scp -i $KEYF -P $PORT -o StrictHostKeyChecking=no -o BatchMode=yes"; break
    fi
  fi
  case "$ST" in exited|offline|stopped) [ "$i" -gt 12 ] && { echo "ABORT: instance status $ST"; exit 5; } ;; esac
  sleep "$WAIT_S"
done
[ -n "$SSH" ] || { echo "ABORT: instance not reachable in 15 min (status=$ST)"; exit 5; }
echo "ssh up after $(( $(date +%s) - T0 ))s: $HOST:$PORT"

# ---- 5. ship code (only what the checks import; no data), start the run detached
tar czf "$OUT/code.tgz" toolkit phase2/sasrec make_synth.py
$SCP "$OUT/code.tgz" "root@$HOST:/root/code.tgz"
$SSH "mkdir -p /root/w && cd /root/w && tar xzf /root/code.tgz && \
      SETUP=1 MAX_S=$RUN_S OUT=/root/w/out nohup bash toolkit/gpu_smoke/run_all.sh > /root/w/nohup.log 2>&1 < /dev/null &"
echo "remote run started $(date -u +%T)"

# ---- 6. poll every 60 s, pulling partial results each time
while :; do
  sleep "$POLL_S"
  $SCP -q "root@$HOST:/root/w/out/results.jsonl" "$OUT/" 2>/dev/null || true
  n=$( { wc -l < "$OUT/results.jsonl"; } 2>/dev/null || echo 0)
  echo "$(date -u +%T) +$(( $(date +%s) - T0 ))s steps done: $n"
  if $SSH test -f /root/w/out/DONE 2>/dev/null; then echo "remote DONE"; break; fi
  if [ $(( $(date +%s) - T0 )) -gt $(( RUN_S + 900 )) ]; then echo "TIMEOUT waiting for DONE; taking what exists"; break; fi
done

# ---- 7. results back (destroy runs from the trap)
$SCP -q -r "root@$HOST:/root/w/out" "$OUT/remote_out" 2>/dev/null || echo "WARN: full copy failed; results.jsonl was pulled during polling"
echo "results: $OUT"
