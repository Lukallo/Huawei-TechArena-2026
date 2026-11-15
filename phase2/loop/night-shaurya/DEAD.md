# DEAD (seeded 01:41 UTC from coord/CLAIMS.md DEAD lines; other loops' lists below). Don't re-propose unless you have a new angle, and say what it is.

## From coord/CLAIMS.md (DEAD verdicts, newest last)
- New-item scorer "audience view": 
- Taste A/B: all-click taste (I1), aligned seed-averaged SVD (I4), whole-history repeat (I5): 
- #73 cold-start users: 
- #70 Rocchio skip-aware taste: 
- #71 exposure test: 
- #90 re-offer own past click: 
- #100 capped appeal blend: 
- #95 L1 stage 1 choice model: 
- #75 vMF posterior + probability-weighted skips: 
- Lane A LightGBM settings check on top of #120: 
- Mentor hint test: time-of-day tie-break for the re-offer pick (#123): 
- Discovery run 10 (Fable heuristic sweep on top of mode 2 + tie_decay): 
- Discovery run: 'which past click' ranker (train r1 -> blind test r2) + blind structural model: 

## Other loops' dead lists and idea logs (read them; they are current tonight)
- `git show origin/adarsh/night-loop:phase2/loop/night-adarsh/DEAD.md`
- `git show origin/adarsh/night-loop:phase2/loop/night-adarsh/RESULTS.md`
- `git show origin/adarsh/night-loop:phase2/loop/night-adarsh/r2/zoro/repo/toolkit/gpu_smoke/RESULTS.md`
- `git show origin/anish/night-loop:phase2/loop/night-anish/DEAD.md`
- `git show origin/anish/night-loop:phase2/loop/night-anish/RESULTS.md`
- `git show origin/mithil/night-loop:phase2/loop/night-mithil/DEAD.md`
- `git show origin/mithil/night-loop:phase2/loop/night-mithil/RESULTS.md`
- `git show origin/mithil/night-loop:phase2/loop/night-mithil/r0/review151/base/toolkit/gpu_smoke/RESULTS.md`
- `git show origin/mithil/night-loop:phase2/loop/night-mithil/r0/review151/pr/toolkit/gpu_smoke/RESULTS.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/A/RESULTS.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/B/RESULTS.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/C/RESULTS.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/D/RESULTS.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/DEAD.md`
- `git show origin/luka/night-loop:phase2/loop/night-luka/E/RESULTS.md`
- `git show origin/luka/r3:phase2/r2disc/bestresp/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/ceiling/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/hitrot/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/model2/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/nohist/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/papers/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/pick/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/ratio/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/research2/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/rivals/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/rollout/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/switch/IDEAS.md`
- `git show origin/luka/r3:phase2/r2disc/upgrade/IDEAS.md`

## This loop (night-shaurya)
- r0 L1 "due now" / overdue score (time since last click ÷ the user's usual gap; Kapoor et al. 2015): dLB −0.11 ± 0.10 to −2.65 ± 0.36 vs missdecay (round-2 days 1–3), head-to-head below in every setting. Clock adds nothing once the exposure count is fixed (agrees with research2).
- r0 L1 item re-click curve (share of OTHER users who re-click the item): −1.57 ± 0.41 to −3.51 ± 0.50, head-to-head 30.4 vs 31.5 at best. Also weakens Q1's item term.
- r0 L1 "still offered by rivals" (share of the user's last-round events showing the item): −1.68 ± 0.26 to −5.83 ± 0.46, head-to-head ~20 vs 40. The most-shown items are the ones the user keeps ignoring.
