# #162 follow-up: the approved MDW5 on round 2 (pre-registered 2026-11-15 12:38 UTC, before the runs)
Claim CLAIMS (this run). Mithil (claude), collaborating with Tanmai's replication (#162, 12:32). Laptop only; nothing changes
in r4fast or the approved zip. Code: `phase2/r3new/r4fast/solution.py` at e523da8 (md5 1d378a53…, no booster.py), the code
in Luka's `model_r4_MDW5.zip`. Data: round-2 input + labels (local copies; labels sha256 as in Tanmai's comment).
Configs: shipped r3c defaults, L1, MD, MDE, **MDW5** (Luka's 12:35 line on #162).
Scoring (`score.py`): x_pred rows matched to label events on (user, timestamp); lower bound (off-slate = 0) on clicked rows;
both-on h2h (both picks on the pooled slate and different); user bootstrap 500; user halves (crc32 parity).

**Checks and what counts as OK (fixed now):**
A. MDW5 vs MDE / MD / L1 / shipped. OK if MDW5 >= MDE within 1 SE on the lower bound and its cold-row change is >= 0.
B. Shuffled-history control (feedback user ids permuted among feedback users, one bijection): MDW5 − shipped within ±1 pt.
C. Per round-2 day (0-4): MDW5 − L1 both-on h2h > 0 on every day.
D. Overfit of the MD constants: grid m in {0.05, 0.1, 0.2, 0.35} x d in {0, 0.1, 0.3} (early-h settings as MDW5); pick the
   best (m, d) on one user half by lower bound, score on the other half, both ways. OK if the held-out half's MDW5 (0.1/0.1)
   is within 1 SE of the held-out best.
E. Luka's 13:00 rule, rehearsed on round-2 cuts without round-1 game (r10/i162): MDW5 − L1 both-on h2h; "switch away" would
   fire if z <= −2. OK if it doesn't fire on any cut.
Any failed check is reported to Luka on #162 as is; no recommendation beyond the numbers.

## Result (2026-11-15 12:41 UTC; `result.out`, `score.py`, `h2h_b.py`; picks from e523da8 on the round-2 input)
| check | result | verdict |
|---|---|---|
| A. MDW5 vs the rest (lower bound) | shipped 0.3634, L1 0.4234, MD 0.5073, MDE 0.5120, **MDW5 0.5120**. MDW5 − MDE +0.00 (cold rows +0.02, 1.4 % of cold picks differ); − MD +0.47 (z 4.6); − L1 +8.86 (z 18.5, halves +8.65/+9.07; h2h +17.5 z 10.7); − shipped +14.86 (z 26.0) | OK |
| B. shuffled history, MDW5 − shipped | +5.79 (0.32): **fails as written** | see B' |
| B'. (post hoc) shuffled, same cold rule: MDW5 − L1 | **−0.19 (0.09)** vs real +8.86; the +5.98 left in B is the cold-rule change (lift → clicks), which uses no user history | warm-rule gain is history-driven; B was mis-specified |
| C. per day 0-4, MDW5 − L1 h2h | +22.9 / +16.5 / +12.3 / +17.3 / +16.6 (z 10.5 / 7.0 / 4.6 / 6.7 / 5.6) | OK |
| D. m/d overfit (select on one half, score the other) | half 0 picks m .1 d 0 → on half 1 −0.25 (0.17) vs MDW5; half 1 picks m .1 d .1 (= MDW5). Plateau m .1-.2 | OK |
| E. Luka's 13:00 rule on no-prior-game cuts | MDW5 = MDE on 100 % of cut rows; h2h vs L1 +13.0 / +18.1 / +9.8 (z 3.8 / 6.4 / 3.2): the switch-away (z <= −2) does not fire | OK |
Limits: round 2 only (the analogue); MD constants were set with round-2 labels in view (D argues against overfit, doesn't
rule it out); NU_WINDOW_DAYS 5 is untested by round 2 (0.02 pt) — its case is the round-4 logging/game ratio (#162).
