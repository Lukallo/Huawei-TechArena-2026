#!/usr/bin/env bash
# Waits for run_sf.sh to finish, then the lw recipe (FT_LOGW, no SPHFIT) at K20/K24, then K28 of the full recipe.
# Board 28 Oct: recipe diversity (lw K14 next to the SPHFIT families) helped; more K's / seeds of one recipe did not.
while ps -ef | grep -q "[r]un_sf.sh"; do sleep 120; done
bash run_lw_hi.sh
KS=28 bash run_sf2.sh
echo CHAIN_DONE $(date +%H:%M)
