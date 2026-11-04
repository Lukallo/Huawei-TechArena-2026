cd /c/Users/luka/magpie
for s in 0 1 2 3 4 5 6 7 8 9; do SEED=$s TAG=_r137k96s$s ARMS=f24 NT=8 python -P tools/loop/mg_r101_f24pp.py 2>&1 | grep -E "arm f24|Error|Trace|memory" | sed "s|^|K96 s$s |"; done
for s in 0 1 2; do K=384 SEED=$s TAG=_r137k384s$s ARMS=f24 NT=8 python -P tools/loop/mg_r101_f24pp.py 2>&1 | grep -E "arm f24|Error|Trace|memory" | sed "s|^|K384 s$s |"; done
echo R137_DONE
