#!/usr/bin/env bash
# Run a grid of box/xfam.py variants: val for every line of a jobs file, gate each, then build finals only for
# the ones that pass. Lines: NAME | xfam switches   (blank lines and # comments are skipped)
#   JOBS=box/jobs_k24.txt PRE=s4b24_ VDATA=data FDATA=data_fb24 P=6 THREADS=16 bash box/drivers/xgrid.sh
# Done markers in box/logs/done/, so re-running skips finished work. Peak ~5-8 GB per job (measure the first).
cd "$(git rev-parse --show-toplevel)"; . .venv/bin/activate; mkdir -p box/logs/done
P=${P:-6}; THREADS=${THREADS:-16}; VDATA=${VDATA:-data}
export PRE VDATA FDATA THREADS
val() {
  n=$1; shift
  [ -f box/logs/done/val_$n ] || { python box/xfam.py --name $n --mode val --data $VDATA --pre $PRE --threads $THREADS "$@" \
    > box/logs/xval_$n.log 2>&1 && touch box/logs/done/val_$n; }
  [ -f box/logs/done/gate_$n ] || { flock box/logs/gate.lock python box/gate.py gate --name $n \
    --val data/box/${n}_va.npy --val-rows data/box/${n}_Rva.npy > box/logs/gate_$n.log 2>&1 && touch box/logs/done/gate_$n; }
  if grep -q "GATE $n: PASS" box/logs/gate_$n.log && [ ! -f box/logs/done/final_$n ]; then
    python box/xfam.py --name $n --mode final --data $FDATA --threads $THREADS "$@" > box/logs/xfin_$n.log 2>&1 \
      && touch box/logs/done/final_$n
  fi
  echo "$(date +%T) $n: $(grep -h "^GATE" box/logs/gate_$n.log 2>/dev/null)"
}
export -f val
grep -v '^\s*\(#\|$\)' "$JOBS" | while IFS='|' read -r n args; do echo "$(echo $n) $args"; done \
  | xargs -P "$P" -L 1 bash -c 'val "$@"' _
echo "$(date +%T) XGRID $JOBS finished"
