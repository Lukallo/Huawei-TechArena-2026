cd /c/Users/luka/magpie
for k in 1 2 3 4 5 6; do
  CUTDAY=$k ROWS=work_c5/frames/c${k}_rows.npy OUTD=work_c5/frames/o$k ARMS=f24 NT=8 python -P tools/loop/mg_r101_f24pp.py 2>&1 | grep -E "arm f24|Error|Trace|Killed" | sed "s|^|f24 c$k |"
  MODE=rows ROWS=work_c5/frames/c${k}_rows.npy CUT=$((1737331200 + k * 86400)) REF_MU=0.340814 REF_SD=0.238863 OUT=work_c5/frames/c${k}_r102.npy python -P tools/loop/mg_r102_bb.py 2>&1 | tail -1 | sed "s|^|r102 c$k |"
done
echo FRAMES_DONE
