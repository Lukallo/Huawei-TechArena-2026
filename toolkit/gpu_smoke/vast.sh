#!/usr/bin/env bash
# Rent one H100 on Vast, run toolkit/gpu_smoke/run_all.sh on it, copy the results back, DESTROY the instance.
# Run on muthur from the repo root:   bash toolkit/gpu_smoke/vast.sh --dry-run    (search only, creates nothing)
#                                     bash toolkit/gpu_smoke/vast.sh              (the paid run)
# Needs: VAST_API_KEY in ~/.config/ops/.env (never printed), `vastai` CLI (pip install vastai), ssh, scp.
# Money guards: price ceiling MAX_DPH ($/h, default 3.00); remote run capped at 2 h; instance destroyed on exit
# (trap) AND by an independent background killer at HARD_S (default 8400 s = 2 h 20 min) even if this script dies.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
MAX_DPH="${MAX_DPH:-3.00}"; HARD_S="${HARD_S:-8400}"; RUN_S="${RUN_S:-7200}"
IMAGE="${IMAGE:-nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04}"
OUT="${OUT:-$ROOT/gpu_smoke_vast_$(date -u +%Y%m%d_%H%M)}"; mkdir -p "$OUT"
LOG="$OUT/vast.log"; exec > >(tee -a "$LOG") 2>&1
KEYF="$HOME/.ssh/vast_ed25519"

# ---- API key: from the env file, into vastai's own key file; never echoed.
set +x
if [ -z "${VAST_API_KEY:-}" ] && [ -f "$HOME/.config/ops/.env" ]; then
  VAST_API_KEY="$(grep -E '^VAST_API_KEY=' "$HOME/.config/ops/.env" | tail -1 | cut -d= -f2- | tr -d '"'"'"' ')"
fi
[ -n "${VAST_API_KEY:-}" ] || { echo "ABORT: VAST_API_KEY not set (put it in ~/.config/ops/.env)"; exit 2; }
command -v vastai >/dev/null || { echo "ABORT: vastai CLI missing (pip install vastai)"; exit 2; }
vastai set api-key "$VAST_API_KEY" >/dev/null 2>&1; unset VAST_API_KEY

# ---- 1. pick the offer
Q="gpu_name=H100_SXM num_gpus=1 verified=true rentable=true reliability>0.98 cuda_vers>=13.0 disk_space>=80 inet_down>=300"
vastai search offers "$Q" -o 'dph_total' --raw > "$OUT/offers.json"
read -r OFFER DPH CUDA REL < <(python3 - "$OUT/offers.json" <<'EOF'
import json, sys
o = json.load(open(sys.argv[1]))
if not o: print("none 0 0 0"); sys.exit()
b = o[0]; print(b["id"], round(b["dph_total"], 3), b.get("cuda_max_good"), round(b.get("reliability2", b.get("reliability", 0)), 4))
EOF
)
echo "best offer: id=$OFFER \$/h=$DPH cuda_max=$CUDA reliability=$REL (of $(python3 -c "import json;print(len(json.load(open('$OUT/offers.json'))))") offers)"
[ "$OFFER" = none ] && { echo "ABORT: no offer matches"; exit 3; }
python3 -c "import sys; sys.exit(0 if float('$DPH') <= float('$MAX_DPH') else 1)" || { echo "ABORT: \$$DPH/h > ceiling \$$MAX_DPH/h"; exit 3; }
echo "worst case cost: \$$(python3 -c "print(round($DPH*$HARD_S/3600,2))") (hard kill at ${HARD_S}s)"
if [ $DRY = 1 ]; then echo "DRY RUN: nothing created."; exit 0; fi

# ---- 2. ssh key (account-level, created once)
[ -f "$KEYF" ] || ssh-keygen -q -t ed25519 -N '' -f "$KEYF" -C gpu-smoke
vastai create ssh-key "$(cat "$KEYF.pub")" >/dev/null 2>&1 || true   # already registered -> harmless error

# ---- 3. create + guards
vastai create instance "$OFFER" --image "$IMAGE" --disk 80 --ssh --direct --raw > "$OUT/create.json"
IID="$(python3 -c "import json;d=json.load(open('$OUT/create.json'));print(d['new_contract'] if d.get('success') else '')")"
[ -n "$IID" ] || { echo "ABORT: create failed: $(cat "$OUT/create.json")"; exit 4; }
echo "$IID" > "$OUT/instance_id"; T0=$(date +%s); echo "created instance $IID at $(date -u +%T)"
destroy() { echo "destroying $IID"; for i in 1 2 3 4 5; do echo y | vastai destroy instance "$IID" && break; sleep 10; done
            echo "elapsed $(( $(date +%s) - T0 ))s, est. cost \$$(python3 -c "print(round($DPH*($(date +%s)-$T0)/3600,2))")"; }
trap destroy EXIT
nohup bash -c "sleep $HARD_S; for i in 1 2 3 4 5; do echo y | vastai destroy instance $IID && break; sleep 30; done" \
  > "$OUT/hard_killer.log" 2>&1 &
echo "hard killer pid $! (destroys $IID at +${HARD_S}s regardless)"

# ---- 4. wait for ssh (max 15 min)
SSH=""
for i in $(seq 1 90); do
  vastai show instance "$IID" --raw > "$OUT/show.json" 2>/dev/null || true
  read -r ST HOST PORT < <(python3 -c "
import json
try: d=json.load(open('$OUT/show.json'))
except Exception: d={}
print(d.get('actual_status') or 'none', d.get('public_ipaddr') or d.get('ssh_host') or 'none',
      (d.get('ports') or {}).get('22/tcp',[{}])[0].get('HostPort') or d.get('ssh_port') or 'none')")
  if [ "$ST" = running ] && [ "$HOST" != none ]; then
    HOST="${HOST%% *}"
    if ssh -i "$KEYF" -p "$PORT" -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes "root@$HOST" true 2>/dev/null; then
      SSH="ssh -i $KEYF -p $PORT -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 root@$HOST"
      SCP="scp -i $KEYF -P $PORT -o StrictHostKeyChecking=no -o BatchMode=yes"; break
    fi
  fi
  sleep 10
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
  sleep 60
  $SCP -q "root@$HOST:/root/w/out/results.jsonl" "$OUT/" 2>/dev/null || true
  n=$(wc -l < "$OUT/results.jsonl" 2>/dev/null || echo 0)
  echo "$(date -u +%T) +$(( $(date +%s) - T0 ))s steps done: $n"
  $SSH test -f /root/w/out/DONE 2>/dev/null && { echo "remote DONE"; break; }
  [ $(( $(date +%s) - T0 )) -gt $(( RUN_S + 900 )) ] && { echo "TIMEOUT waiting for DONE; taking what exists"; break; }
done

# ---- 7. results back (destroy runs from the trap)
$SCP -q -r "root@$HOST:/root/w/out" "$OUT/remote_out" 2>/dev/null || echo "WARN: full copy failed; results.jsonl was pulled during polling"
echo "results: $OUT"
