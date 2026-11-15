# r3 Zoro: do the _r3_rules picks survive every fallback path? PASS, no drop, no patch needed
Config #151 {reoffer_recent 2, tie_decay 0, warm_rule missdecay, new_user_item prev_round}; #153 = same + warm_early_h 36. Builds copied to s151/s153 (no model), s151f/s153f (+ Franky fake model). Inputs: Franky d_r2 (= r2in, feedback unzipped), d_r3 (synthetic r3), d_r3b (r3 + 300 no-history users, catalogue changes).
Why: _r3_rules writes into ro_key in _precompute_reoffer; score_rows (model path) and _ro_ranked (all fallback paths incl. _rescue, early tail) both read ro_key first, so the picks match by construction. Measured below: main-path pick = ro_key; out!=ro and out!=main-path (fake model ok run) on every ro row.
```
151_load_raise_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 4.5 | rules ('missdecay', '4046', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
151_load_slow_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 77.4 | rules ('missdecay', '4046', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
151_nomodel_d_r2: rows 75000 dup 0 off 0 inval 0 miss 0 wall 3.2 | rules ('missdecay', '12660', '10020') | ro rows 71630, out!=ro 0, out!=main-path(ok) on ro rows 0
151_nomodel_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 4.4 | rules ('missdecay', '4046', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
151_nomodel_d_r3b: rows 75000 dup 0 off 0 inval 0 miss 0 wall 4.3 | rules ('missdecay', '3702', '4500') | ro rows 54632, out!=ro 0, out!=main-path(ok) on ro rows 0
151_ok_d_r2: rows 75000 dup 0 off 0 inval 0 miss 0 wall 5.8 | rules ('missdecay', '12660', '10020') | ro rows 71630, out!=ro 0, out!=main-path(ok) on ro rows 0
151_ok_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 7.4 | rules ('missdecay', '4046', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
151_ok_d_r3b: rows 75000 dup 0 off 0 inval 0 miss 0 wall 7.2 | rules ('missdecay', '3702', '4500') | ro rows 54632, out!=ro 0, out!=main-path(ok) on ro rows 0
151_score_raise_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 4.6 | rules ('missdecay', '4046', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
151_score_raise_late_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 4.8 | rules ('missdecay', '4046', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
151_score_slow_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 180.1 | rules ('missdecay', '4046', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
153_load_raise_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 4.8 | rules ('missdecay', '4885', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
153_load_slow_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 77.4 | rules ('missdecay', '4885', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
153_nomodel_d_r2: rows 75000 dup 0 off 0 inval 0 miss 0 wall 3.1 | rules ('missdecay', '14480', '10020') | ro rows 71630, out!=ro 0, out!=main-path(ok) on ro rows 0
153_nomodel_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 4.3 | rules ('missdecay', '4885', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
153_nomodel_d_r3b: rows 75000 dup 0 off 0 inval 0 miss 0 wall 4.4 | rules ('missdecay', '4726', '4500') | ro rows 54632, out!=ro 0, out!=main-path(ok) on ro rows 0
153_ok_d_r2: rows 75000 dup 0 off 0 inval 0 miss 0 wall 5.9 | rules ('missdecay', '14480', '10020') | ro rows 71630, out!=ro 0, out!=main-path(ok) on ro rows 0
153_ok_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 7.5 | rules ('missdecay', '4885', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
153_ok_d_r3b: rows 75000 dup 0 off 0 inval 0 miss 0 wall 7.4 | rules ('missdecay', '4726', '4500') | ro rows 54632, out!=ro 0, out!=main-path(ok) on ro rows 0
153_score_raise_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 4.8 | rules ('missdecay', '4885', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
153_score_raise_late_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 4.9 | rules ('missdecay', '4885', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
153_score_slow_d_r3: rows 75000 dup 0 off 0 inval 0 miss 0 wall 180.1 | rules ('missdecay', '4885', '0') | ro rows 74551, out!=ro 0, out!=main-path(ok) on ro rows 0
```
Early tail rows: load_slow 70 s yielded 2,048 (#151) / 2,048 (#153) rows early, all with the rules. score_raise_late: 2,304 model rows + 72,696 fallback rows, 0 mismatch. No '!!' lines in any log. #153 vs #151: 1,938 picks differ on d_r2 (warm_early_h effect), as expected.
Residual (not rule-specific): rows yielded before the events are read (events > early_s 60 s; ~2 s at r3 size) get the popularity fallback on every config. No PATCH.diff; no replay cost (drop = 0 rows).
