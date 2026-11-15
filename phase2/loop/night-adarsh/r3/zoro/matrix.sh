cd C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/zoro
F=../../r0/franky
B=$1
if [ "$B" = 151 ]; then C='{"settings": {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"}}'
else C='{"settings": {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round", "warm_early_h": 36}}'; fi
run() { name=$1; shift; echo "== $name" >> matrix_$B.log; "$@" > logs/$name.txt 2>&1; grep -E "RESULT" logs/$name.txt >> matrix_$B.log; grep -E "done:|MODEL UNAVAIL|model stopped|deadline|r3 rules|r3 new_user|rows yielded with the fallback|model loaded|!!" logs/$name.txt | cut -c1-300 >> matrix_$B.log; }
mkdir -p logs out ro; rm -f matrix_$B.log matrix_$B.done
for d in d_r2 d_r3 d_r3b; do
  RO_OUT=ro/${B}_nomodel_$d.json run ${B}_nomodel_$d python run1.py s$B $F/$d out/${B}_nomodel_$d.csv "$C" p_ro.py
  FAKE_MODE=ok RO_OUT=ro/${B}_ok_$d.json run ${B}_ok_$d python run1.py s${B}f $F/$d out/${B}_ok_$d.csv "$C" p_ro.py
done
for m in load_raise score_raise score_raise_late score_slow; do FAKE_MODE=$m RO_OUT=ro/${B}_${m}_d_r3.json run ${B}_${m}_d_r3 python run1.py s${B}f $F/d_r3 out/${B}_${m}_d_r3.csv "$C" p_ro.py; done
FAKE_MODE=load_slow FAKE_LOAD_S=70 RO_OUT=ro/${B}_load_slow_d_r3.json run ${B}_load_slow_d_r3 python run1.py s${B}f $F/d_r3 out/${B}_load_slow_d_r3.csv "$C" p_ro.py
touch matrix_$B.done
