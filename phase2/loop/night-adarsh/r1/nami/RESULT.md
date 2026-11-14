# Nami r1: tie-break levers among tied top-count valid past clicks. Result: NOTHING clears the bar.

Script: tieprobe.py (python tieprobe.py 3 4). Logs: log_T34.txt, log_T34_H.txt; res_T3.0.pkl / res_T4.0.pkl.
Frame: Robin's harness (ev.pkl, bestresp_r3 pick with the round-3 policy, metrics() copied with user bootstrap 300).
History strictly before R0+T days. Only rows changed: r3 pick == shipped tie pick (rival switch not fired) and >= 2 valid
past clicks share the top count: 2,143 rows at T=3 (600 are 1-1 ties), 941 at T=4. All other rows keep the r3 pick.
Within a variant the new key comes first, then the r3 order (dsum decay 0.95, last click).

Variants tried: 18 (17 real + 1 sanity reverse). dLB vs r3 policy on all 12,121 / 6,065 warm rows, (SE), changed rows, h2h.

| variant | T=3 dLB (SE) | T=4 dLB (SE) | h2h T3 / T4 |
|---|---|---|---|
| A fewest skips (shown, not clicked) since its last click | -1.63 (0.24) | -1.01 (0.22) | -2.3 / +4.0 |
| A2 demote item skipped >= 2 since last click | -1.16 (0.18) | -0.94 (0.18) | +7.9 / +5.1 |
| A3 fewest losses (other item clicked) since last click | -0.77 (0.21) | -0.48 (0.18) | -6.4 / -4.3 |
| B fewest clicks on other items since last click (= "moved away", B2 identical) | -0.63 (0.21) | -0.26 (0.18) | -10.3 / -5.2 |
| C more clicks won on pooled slates (C2 k-k only same; C3 1-1 only changes 0 rows) | -0.15 (0.09) | 0.00 (0.09) | -43.6 / +2.6 |
| D higher user CTR on the item | -1.78 (0.20) | -1.04 (0.22) | +7.9 / +24.4 |
| E global pooled win share, leave-user-out, history only | -0.78 (0.27) | +0.03 (0.33) | -5.1 / +1.9 |
| E2 global win share, last day before T only | -0.77 (0.27) | -0.21 (0.32) | -2.0 / +1.4 |
| F clicks made on larger slates | -0.40 (0.17) | -0.23 (0.16) | +5.0 / +6.7 |
| G newer first click (new item over old) | 0.00 (0.15) | +0.18 (0.14) | -22.4 / -6.7 |
| G2 older first click, k-k ties | -1.74 (0.30) | -1.09 (0.32) | -13.1 / -9.3 |
| H skip rate, both exposed since last click | 0 rows changed | 0 rows | - |
| H2 skips >= 2 demote, only if all tied items exposed since | -0.24 (0.09) | -0.20 (0.09) | +13.3 (n=60) / +22.2 (n=9) |
| H3 fewest skips, only if all tied items on last 5 slates | -0.97 (0.22) | -0.50 (0.19) | -7.4 / -3.2 |
| Z sanity: reverse the r3 tie order | -2.37 (0.34) | -1.04 (0.39) | -13.1 / -6.3 |

Best number: G (newer first click) 0.00 (0.15) at T=3, +0.18 (0.14) at T=4: noise, fails the probe bar.

## Reading
1. The r3 tie order (decayed recency) is locally optimal on LB: every taste signal tried loses, and the reverse order
   costs -2.4, so recency carries the signal and the rest is already in it.
2. Why the skip/CTR families lose: an item the user keeps being shown and skipping is an item rivals keep offering, so
   it is on the next slate; demoting it lowers on-slate share (93.6 -> 88-90 %) much more than it raises on-slate
   score (+1.1..+1.7). The h2h gains (A2 +7.9/+5.1, D +7.9/+24.4, H2 +13/+22 on tiny n) are on both-on-slate rows only,
   the selection artefact already listed in DEAD. Under the real-round yardstick (our item always on slate) D/A2 might
   be worth more, but that is model-valued and unmeasurable until round-2 labels exist: a weak BET at most, not a lever.
3. Global item appeal (LOO, history-only, also last-day momentum) stays dead on ties: sign flips by split.

## Where it would have gone
venue/solution/bestresp.py, pick(), the tie-break block (`if dec > 0 or tc > 0:` lexsort over
(nclk, flag, dsum, last_clk)) — a new key would be inserted between flag and dsum. Nothing to queue.
