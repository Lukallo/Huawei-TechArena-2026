# Round-3 realised score of our submitted picks (Tanmai, 15 Nov 14:12 UTC; #166 item B)

Luka's `phase2/r3new/r4plan/r3labels.py` (luka/r3-newmodel), run as is, `--boot 200`.
- Labels: `venue_data/round-3/phase-2-round-3-labels.GAME.parquet` (luka/round3-data 30f3356b), written to CSV unchanged.
- Input: round-3 organiser input, the 4 feedback parquet parts concatenated in order.
- OURS: r4fast `solution.py` e523da80 (md5 1d378a53) with the r3c_last config {COLD_RULE clicks, BURNT_SKIP 0}. Nihal
  verified (12:50, 13:55) that this is byte-identical to the submitted r3c_last picks on this input. REPEAT_RECLICKED 0 or 1
  gives identical picks here (K = 1).
- CAND: MDW5 (the approved round-4 config), same code.

Full output: `r3labels_out.txt`. Headline numbers are in the #166 comment.
