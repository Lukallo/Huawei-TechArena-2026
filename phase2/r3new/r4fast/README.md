# r4fast: r3c fast policy + missdecay warm rule + windowed cold ranking

`solution.py` = r3c/solution.py plus default-off settings (config.json `{"settings": {...}}` next to the file, or env `SOLUTION_<KEY>`):

| setting | default | meaning |
|---|---|---|
| WARM_RULE | "" | "missdecay": warm rows get, among the user's past clicks valid at the row time, max of num/(1+d*since) (num alone when <= 0), num = c - m*(shows-c); tie -> most recent click. K/BURNT_SKIP/PHASE_MIN are ignored when this is on |
| warm_m, warm_d | 0.1, 0.1 | m, d |
| warm_early_h | 0.0 | >0: rows before min(x_pred t) + this many hours use warm_early_m / warm_early_d |
| warm_early_m, warm_early_d | 0.2, 0.1 | early m, d |
| NU_WINDOW_DAYS | 0.0 | >0: cold ranking = clicks in the last N days of feedback (tie -> all-time clicks); 0 = COLD_RULE as before |

Stats (c, shows, since) use all feedback, which precedes x_pred in every round so far (same as "strictly before the row time").
Cold rows (no valid past click) keep the r3c logic: first ranked item valid at the row time that the user was not shown, else first valid.

## Config lines (config.json)

- r3c as submitted in round 3 (byte-identical to r3c/p_last.csv):
  `{"settings": {"K": 1, "BURNT_SKIP": 0, "PHASE_MIN": 0, "REPEAT_RECLICKED": 0, "COLD_RULE": "clicks"}}`
- missdecay only (= r3test2/p_miss.csv warm rows):
  `{"settings": {"K": 1, "BURNT_SKIP": 0, "COLD_RULE": "clicks", "WARM_RULE": "missdecay", "NU_WINDOW_DAYS": 5}}`
- missdecay + early 36 h (= day0/p_early36.csv warm rows):
  `{"settings": {"K": 1, "BURNT_SKIP": 0, "COLD_RULE": "clicks", "WARM_RULE": "missdecay", "warm_early_h": 36, "NU_WINDOW_DAYS": 5}}`

## Checks (laptop)

- Default config on round-3 input: identical bytes to r3c/p_last.csv (16 s).
- Round-2 input, warm rows (61,610 with a valid past click): 100.000 % agreement with p_early36.csv and with p_miss.csv; no-event users (10,020 rows, NU_WINDOW_DAYS 5) also 100 % vs p_early36.csv.
- Timing with missdecay + early 36: round-3 input 21.5 s; round-3 feedback doubled (12.0 M long rows, time-shifted copy) 30.6 s.
- Every run: each rowid exactly once, all items valid at the row time.
- Self-check: `python solution.py <data_dir> [out.csv]` prints time, row/rowid/validity checks.
