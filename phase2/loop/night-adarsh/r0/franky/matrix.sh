cd C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/franky
GO='{"settings": {"reoffer_recent": 4, "br_mode": "rival", "br_rival_thr": 0.7, "tie_decay": 0.95, "tie_consensus": 0}}'
run() { name=$1; shift; echo "== $name" >> matrix.log; "$@" > logs_$name.txt 2>&1; grep -E "RESULT" logs_$name.txt >> matrix.log; grep -E "done:|MODEL UNAVAIL|model stopped|deadline|bestresp failed|rows yielded with the fallback|model loaded" logs_$name.txt | cut -c1-300 >> matrix.log; }
rm -f matrix.log
FAKE_MODE=ok BR_OUT=br_fake_ok.json RO_OUT=ro_fake_ok.json run fake_ok python run1.py sol_fake d_r3 out_fake_ok.csv "$GO" p_dump.py
FAKE_MODE=load_raise run load_raise python run1.py sol_fake d_r3 out_load_raise.csv "$GO"
FAKE_MODE=score_raise run score_raise python run1.py sol_fake d_r3 out_score_raise.csv "$GO"
FAKE_MODE=score_raise_late run score_raise_late python run1.py sol_fake d_r3 out_score_raise_late.csv "$GO"
FAKE_MODE=ok run br_raise python run1.py sol_fake d_r3 out_br_raise.csv "$GO" p_brraise.py
FAKE_MODE=ok run newusers_catchg python run1.py sol_fake d_r3b out_newusers.csv "$GO"
FAKE_MODE=load_slow FAKE_LOAD_S=70 run load_slow70 python run1.py sol_fake d_r3 out_load_slow.csv "$GO"
FAKE_MODE=score_slow run score_slow python run1.py sol_fake d_r3 out_score_slow.csv "$GO"
FAKE_MODE=ok run x2_fb python run1.py sol_fake d_r3x2 out_x2.csv "$GO"
FAKE_MODE=ok run x2_nomodel python run1.py sol d_r3x2 out_x2_nomodel.csv "$GO"
touch matrix.done
