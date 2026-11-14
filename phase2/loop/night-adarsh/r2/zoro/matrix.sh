cd C:/ta/night-adarsh/phase2/loop/night-adarsh/r2/zoro
F=../../r0/franky
GO='{"settings": {"reoffer_recent": 4, "br_mode": "rival", "br_rival_thr": 0.7, "tie_decay": 0.95, "tie_consensus": 0}}'
G0='{"settings": {"reoffer_recent": 4, "br_mode": "rival", "br_rival_thr": 0.7, "tie_decay": 0.95, "tie_consensus": 0, "br_on_fallback": 0}}'
G1='{"settings": {"reoffer_recent": 4, "br_mode": "rival", "br_rival_thr": 0.7, "tie_decay": 0.95, "tie_consensus": 0, "br_on_fallback": 1}}'
run() { name=$1; shift; echo "== $name" >> matrix.log; "$@" > logs_$name.txt 2>&1; grep -E "RESULT" logs_$name.txt >> matrix.log; grep -E "done:|MODEL UNAVAIL|model stopped|deadline|bestresp:|rows yielded with the fallback|model loaded" logs_$name.txt | cut -c1-300 >> matrix.log; }
rm -f matrix.log matrix.done
run a_base python run1.py sol_base $F/d_r2 out_a_base.csv "$GO"
run a_noflag python run1.py sol $F/d_r2 out_a_noflag.csv "$GO"
run a_flag0 python run1.py sol $F/d_r2 out_a_flag0.csv "$G0"
run a_raw_base python run1.py sol_base C:/ta/data/r2in out_a_raw_base.csv "$GO"
run a_raw_flag0 python run1.py sol C:/ta/data/r2in out_a_raw_flag0.csv "$G0"
BR_OUT=br_b.json RO_OUT=ro_b.json run b_flag1 python run1.py sol $F/d_r2 out_b_flag1.csv "$G1" p_dump.py
BR_OUT=br_r3nm.json RO_OUT=ro_r3nm.json run c_r3_nomodel python run1.py sol $F/d_r3 out_c_r3_nomodel.csv "$G1" p_dump.py
run c_r3_nomodel_f0 python run1.py sol $F/d_r3 out_c_r3_nomodel_f0.csv "$G0"
FAKE_MODE=ok BR_OUT=br_c_ok.json RO_OUT=ro_c_ok.json run c_fake_ok python run1.py sol_fake $F/d_r3 out_c_fake_ok.csv "$G1" p_dump.py
for m in load_raise score_raise score_raise_late score_slow; do FAKE_MODE=$m BR_OUT=br_c_$m.json RO_OUT=ro_c_$m.json run c_$m python run1.py sol_fake $F/d_r3 out_c_$m.csv "$G1" p_dump.py; done
FAKE_MODE=load_slow FAKE_LOAD_S=70 BR_OUT=br_c_load_slow.json RO_OUT=ro_c_load_slow.json run c_load_slow python run1.py sol_fake $F/d_r3 out_c_load_slow.csv "$G1" p_dump.py
touch matrix.done
