# DEAD (don't re-propose without a new angle; say what it is)
- mode 4 'model' best response: -4.7/-5.0 LB in replays; mode 4 'rival' (r2 submit): -0.47 vs mode 2 on r2 labels; rival switch h2h -12.9 +- 3.8
- warm_guard 0.5 insurance: -0.72 +- 0.12 official vs unguarded missdecay
- missdecay grid: m 0.05-0.3 x d 0.05-0.2 all within noise of m0.1 d0.1 or worse (m=0: -2.48); ratio k4/k8/k12 within noise; k6 +0.47 +- 0.25 (tie)
- tie_decay 0.95 on top of r3: 0.00; nu_window_days 2/10: 0.00
- #147 tie_consensus (rival-consensus tie-break): pure slate-presence gain, h2h -4 +- 4
- learned 'which past click' rankers (clogit 5/10/24 feats, GBM lambdarank), train r1 -> test r2, prereg: -0.65 .. -6.9
- blind structural choice model: 48.39 (r2); round-2-tuned v2 49.46 < 50.74
- walk-forward LightGBM 'match the top' blind: 43.44; r2-informed V3 49.86 < 50.74
- rotating picks across a user's 15 rows: no observable signal to condition on (known-user hit flat by row index)
- run 10: 171 override heuristics; run 11: valid_to tie-break, expiry demotion, second-hit swap (sign-unstable)
- Mithil/Adarsh/Anish loops hold: PR #151 code review, ties/staleness on r3, in-round state + round-4 bet sizing,
  lane-A scorer, no-valid-click 'what to offer', the game / rival offers. Don't duplicate; check board #148.
- (reframe R, 02:30-03:20) fatigue recovering with time since miss (tau 2 d): +0.13 (0.06) over the 36 h hybrid; penalise only lost-to-other misses: -1.24..-1.82; k-th row or user-clock instead of round clock: worse than clock<36 h; last click -8.40; age decay -0.28..-1.56; game-click weight >1 -0.69..-1.94; hour-of-day match -0.46; capping game counts -0.34/-7.23
- (G Fable, 04:00-04:50) H1 depth-gated day-0 rule: passes only on pseudo-rounds inside round 2; at the real round-2 start the day-0 gain came entirely from full-depth users (15 r1 events), by r1 clicks 1-9 positive, 10+ = 0.00 (0.02). Not adopted. H2 recent-round click weight, H3 lighter penalty for deep users, slate-size/1-n/decayed misses: null.
