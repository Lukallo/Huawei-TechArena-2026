# Pre-registration: per-item cap on top of laneA_mask (winston, 9 Nov 2026)

Approved by marsellus in ops #4 (comment 6743952355). Committed BEFORE any confirm run. The exploratory run that
motivated it (seeds 0–3, plain lane A, `results/CAP.md`) is not part of this test.

**Question.** Does a per-item cap (`solver.policy`, value = lane A p after masking) add to `laneA_mask`, the market-v3
default? If yes, it becomes switch rule 5 ("clones or a twin detected → add cap"), not the default.

**Setup (fixed now).**
- Code: market-v3 @ 4350eb9c (worktree); `phase2/policy/cap_market_check.py --base mask` at the commit that adds
  `--base`, which comes after this file.
- Worlds (as in market-v3 `sweep.py`): base, B_crowd_bots, h2_clones, B_crowd_clones, h2_twin, v3_full.
- Seeds **4, 5, 6, 7**. 2000 users, 1000 items, 1000 requests per round, 4 rounds, release=own, paired: same world,
  users, rivals and noise; only our offers differ.
- Policies:
  - `mask`: lane A best after masking items this user rejected or skipped from us; the same masking code as
    `slearn.arm_picks`;
  - `mask+cap0.002`;
  - `mask+cap0.005`.

  The cap is ceil(share × requests) users per item per round. The solver runs on the masked p; a user left
  without an offer gets the mask pick.
- Metric: `exp_share` averaged over the 4 rounds. For each seed, d_s = (cap policy) − (mask).

**Pass rule, per cap level.**
- **World pass:** d_s > 0 on ≥ 3 of 4 seeds, and mean(d) > 2·SE, with SE = sd(d_s)/√4.
- **Overall PASS:** the world passes in ≥ 3 of the 4 clone/crowd worlds (B_crowd_bots, h2_clones, B_crowd_clones,
  h2_twin), and mean(d) ≥ −0.003 in base.
- v3_full is reported, not gated.
- If both levels pass, the recommended level is the one with the larger median gain over the 4 clone/crowd worlds.

Nothing else is tested, and nothing is re-run with other settings after the result has been read.
