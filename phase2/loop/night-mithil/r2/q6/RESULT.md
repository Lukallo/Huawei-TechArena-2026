# Q6 RESULT: R1 lambdarank in lane A -> points (round-2 replay, PREREG.md)
- Setting: OfferModel(gbdt_objective="lambdarank") / build env VENUE_GBDT_OBJECTIVE, default off (setting.diff; code/ copy).
  Also needed: build.py checkpoint key must include the env var (else the default checkpoint is silently reused; seen here).
- Default check: model files byte-identical to r0/analyst stage (fresh retrain with the final code); offers_default.csv
  byte-identical to r0/analyst/r3_offers_r2.csv (md5 72719fc9...).
- R1 build: rank groups train 12,300 events (64,830 rows), early-stop 6,083 (34,606 rows); best_iter 137 (binary 119).
- Picks changed 1,776 of 75,000, all on lane A rows (3,370 rows = ro_key None, hook); 0 elsewhere.
- Overall 50.82 vs 50.74: dLB +0.083 (SE 0.072, z 1.14), P(gain>0) 0.87, worst (g-2SE) -0.06. (score_round.py: +0.08, SE 0.07)
- Lane A rows (764 clicked): 19.50 vs 15.84 hit rate, +3.66 (SE 3.18), wins 113 / losses 85; = the whole overall gain.
- check_local on rank_r3cfg.zip: CHECK PASS 75,000/75,000, invalid 0, dup 0, wall 57.5 s (2 threads).
- Verdict vs PREREG: below the lever bar (+0.30 at 2 SE) -> BET: +0.08 +- 0.07, P>0 0.87, downside ~-0.06.
- Caveat: sigmoid(rank score) is not a probability; lane A's new-item scorer probs compete with it in the same argmax.
