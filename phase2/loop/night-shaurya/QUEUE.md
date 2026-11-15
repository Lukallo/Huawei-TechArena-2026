# QUEUE (night loop shaurya). Format: `## Q<n> [OPEN|RUNNING|PASS|FAIL|BLOCKED: reason] title`

Bars are the ones in BRIEF_COMMON.md. Every item: mechanism, evidence, pre-registered bar, where it goes in the code
(a `warm_rule` value in `_r3_rules`, default off), and a leak note.

## Q1 [FAIL: -11.24 ± 0.58] Quality × recency repeat consumption (Benson, Kumar & Tomkins, WWW 2016; Anderson et al., WWW 2014)
- **Mechanism:** P(re-pick i) ∝ q(i) · f(k_i).
  - q = item re-pickability: the Beta-smoothed share of wins when the item was a re-consumption candidate, estimated
    from other users.
  - f(k) = the empirical curve for the winner being the k-th most recent distinct past click.
  - The papers agent tested the recency power law WITHOUT item quality (rejected); this adds q and an estimated f.
- **Evidence:** none yet (pre-registered rule from `phase2/probes/2026-11-14_shaurya-ideas/PREREG2.md`, PR #146,
  not run).
- **Bar:** lever PASS. **Code:** `warm_rule: "repeatq"`.
- **Leak:** q and f are fitted on events strictly before the held-out time.

## Q2 [FAIL: -11.21 ± 0.54] First-order Markov next item (item-to-item transitions; the Markov half of FPMC, Rendle et al. WWW 2010)
- **Mechanism:** T[a][b] counts how often a user's next click after a was b. Candidates = the user's valid past
  clicks plus the valid successors of their last click; pick argmax P(b | last click). It can offer never-clicked
  items. research2's Markov chain models user state, not item transitions.
- **Bar:** lever PASS. Also report the share of non-past picks and their on-slate rate (an off-slate risk).
- **Code:** `warm_rule: "markov"`. **Leak:** transitions from clicks before the held-out time only.

## Q3 [FAIL: -2.32 ± 0.30] Borda rank aggregation (Dwork, Kumar, Naor & Sivakumar, WWW 2001)
- **Mechanism:** the rank sum over four rankings of the valid past clicks: clicks c, missdecay's score, recency, and
  item q (Q1). Unsupervised, with no hand-weighted formula.
- **Bar:** lever PASS. **Code:** `warm_rule: "borda"`. **Leak:** as Q1.

## Q4 [FAIL: confirm -1.44 ± 0.46] Boredom / item lifetime (Benson et al. 2016: re-consumption ends when an item "dies" for the user; Kapoor et al. 2015, boredom)
- **Mechanism:** per item, a hazard of abandonment as a function of how many times the user has already consumed it.
  An item past its typical lifetime (count of clicks relative to its population re-click curve) is down-weighted.
  Explicitly NOT probed by the papers agent.
- **Bar:** lever PASS. **Code:** `warm_rule` variant, or a multiplier on missdecay.
- **Leak:** the lifetime curve is fitted before the held-out time.

## Q5 [FAIL: confirm -0.20 ± 0.23, not a bet; was bet-check, below the LB probe bar] Gap growth: lifetime by time (Benson et al. 2016)
- **Mechanism:** for items with ≥ 3 user clicks, down-weight the item when the user's latest gap between clicks on it
  is longer than their earlier gaps (the item is "dying" for them). A multiplier on missdecay's score.
- **Probe (L1, r0/lever/IDEAS.md, round-2 days 1–3):** best setting dLB +0.22 ± 0.18, 3.3 % of picks changed.
  Head-to-head where both picks are on the slate: **39.1 vs 27.2 (n 552, diff SE 5.5)**, +7 to +12 in every
  variant. Other settings give −0.28 to +0.09 dLB.
- **Why queued anyway:** the round-2 LB favours the status quo (74.4 % of missdecay's picks = our submitted round-2
  item, always on the slate), so a head-to-head-only gain may be real. Test it as a BET (EV, SE, P > 0, worst case)
  on the emulation T=3 / T=4, which has no own-offer bias, plus the head-to-head on round-2 days 4–5.
- **Code:** default-off multiplier on missdecay in `_r3_rules`. **Leak:** gaps from history before the row only.

## Q6 [FAIL: confirm +0.10 ± 0.29; = #152 day-0 effect, independent replication +0.54 ± 0.11] missdecay miss weight warm_m 0.15
- **Mechanism:** a heavier penalty for times the item was shown to the user and not clicked. This is a parameter of
  the round-3 rule, not a new signal.
- **Probe (L2, r1/lever/IDEAS.md, round-2 days 1–3 only, 18,521 warm rows):**
  - m = 0.15: dLB +0.74 ± 0.23 (3.3 SE); ≥ 3-candidate rows +0.79 ± 0.26; on-slate 99.25 vs 99.72 %;
    head-to-head +19.2 ± 4.3 (n 887).
  - m = 0.2: +0.90 ± 0.31.
  - 31 variants were tried in L2's search, so discount to about 75 %.
- **Pre-registered:** m = 0.15 is primary, m = 0.2 secondary. The confirm is round-2 days 4–5, which nobody has
  looked at.
- **Code:** none needed. The config line is `"warm_m": 0.15` (the setting already exists in `luka/r3-build`).
- **Leak:** history before the round only.

## Q7 [FAIL: confirm -1.43 ± 0.52; round-clock confound, nothing beyond #152] Calibrated table instead of missdecay's formula (Fable fresh eyes, r2/fresh/IDEAS.md)
- **Mechanism:** estimate P(click | shown, c, misses, since) by counting over binned states in the history's round-1
  events, then offer the valid past click with the highest calibrated rate. This is an empirical replacement for the
  hand-set formula.
- **Probe (round-2 days 1–3):** dLB +0.89 ± 0.38 (z 2.3); restricted to missdecay's top 3, +0.93 ± 0.38.
  Head-to-head +11.2 ± 2.3 (n 2,818).
  - It is fragile: counting clicked events only gives +0.06, and caps of 8 instead of 6 give −2.08.
  - About 30 variants were tried, so discount it.
  - Mis-ordered band: where missdecay's score is 1.0–1.64 (1,311 rows), its pick hits 27.5 % vs the runner-up's
    30.7 %.
- **Pre-registered for the confirm (round-2 days 4–5, unseen):** the table exactly as Fable's best variant is
  primary; the top-3 restriction is secondary. Report it vs #152's day-0 rule as well, because Q6 showed the day
  split is confounded with the round clock.
- **Code:** a new `warm_rule: "table"` in `_r3_rules`, default off (the table is computed from the round's feedback
  at load time). **Leak:** the table is counted only on events before the round.
