#!/usr/bin/env bash
# Exit (to wake the session) when a new gate result / done marker appears, or after MAXS seconds.
cd "$(dirname "$0")/../.."; MAXS=${MAXS:-1800}
snap() { ls box/work/*/fam_*_GATED box/work/*/fam_*_FINAL_DONE ../jobs/m*/*.done box/work/j6_*/*DONE box/work/j6_*/GATED box/work/j6_*/*/*DONE data/box/*_va.npy 2>/dev/null | sort; }
a=$(snap); t=0
while [ $t -lt $MAXS ]; do sleep 30; t=$((t+30)); b=$(snap); [ "$a" != "$b" ] && { comm -13 <(echo "$a") <(echo "$b"); exit 0; }; done
echo "timeout $(date +%T)"; uptime; free -g | sed -n 2p
