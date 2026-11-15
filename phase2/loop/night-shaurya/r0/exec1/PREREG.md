# PREREG: E1 (Q1 repeatq, Q2 markov, Q3 borda) vs missdecay, warm rows
Written before any round-2 confirm (days 4-5) number for Q1/Q2/Q3 was computed. Code: `e1.py` (this folder).

## Disclosure (before writing this file)
- `python e1.py repro` (log `repro.log`) printed: the missdecay reproduction, round-2 numbers for missdecay and
  mostclicked only (all splits), and, by accident of the script, the **emulation T=3/T=4 numbers for every variant and
  control below**. So the emulation (secondary split) is NOT blind for these rules. The round-2 select and confirm
  splits for Q1/Q2/Q3 were not computed yet. Nothing was changed after seeing the emulation (rules below are the ones
  coded before the run).

## Population and metric
- Round 2: x_pred rows joined to label events (ts >= 1736812800) on (user_id, timestamp), clicked events only.
  Warm = the user has >= 1 past click (r2in feedback_long, all of it is strictly before round 2) valid at the row time
  (r2in catalogue, valid_from <= t < valid_to). hit = pick == clicked item; on-slate = pick in the event's label items.
- Splits: select = round-2 days 1-3 (ts - R2 in [0, 3d)); confirm = days 4-5; pooled = all.
- Emulation (secondary): history = r2in feedback events with ts < R0 + T days (R0 = 1736380800), test = clicked
  events with ts >= that; slate = the event's displayed items; validity from the r1in catalogue. T = 3, 4.
- dLB = paired difference in LB (off-slate = loss) vs missdecay on the same rows, points; user-bootstrap SE (1,000).
  Reported on the warm-row scale and on the overall scale (x warm share 0.8626 of the clicked round-2 rows).
- Head-to-head: rows where both picks are on the slate and differ; wins / losses / mean difference.

## Rules (common: candidates C = the user's past clicks valid at the row time)
- **missdecay** (yardstick): max (c - 0.1 (s - c)) / (1 + 0.1 since) (numerator alone if <= 0), tie -> most recent click.
- **Q1 repeatq**: max q(i) * f(k_i), tie -> most recent click.
  - q(i) = (wins_i + 5 q0) / (cands_i + 5), from history clicked events where i was displayed and was a past click of
    that user (a re-consumption candidate); win = it was clicked; **leave-user-out** (the row's user's own
    contributions removed); q0 = pooled win rate.
  - f(k) = (w_k + 1) / (n_k + 2), k = rank of i among the user's distinct past clicks by last-click time (1 = most
    recent), capped at 10, counted on the same candidate set.
- **Q2 markov**: T[a][b] = count of consecutive clicks a -> b (per user, all history users, strictly before the row).
  a = the user's last click. Candidates = C plus successors b of a valid at the row time. Pick argmax
  P(b|a) = T[a][b] / (sum_b T[a][b] + 1), tie -> missdecay order. No transitions from a, or best P = 0 -> missdecay.
- **Q3 borda**: average-rank (1 = best) sums over C of four rankings: c, missdecay score, recency (last click), q (Q1's
  q, strength 5, leave-user-out). Pick the minimum sum, tie -> missdecay order.

## Variants (counted; select on round-2 days 1-3 only)
- Q1: v1 (above), v2 = prior strength 20. (2)
- Q2: v1 (above, successors allowed), v2 = past clicks only. (2)
- Q3: v1 (4 rankings), v2 = 3 rankings without q. (2)
- Total 6 variants (+3 controls). The variant with the best select-split dLB per rule is the one confirmed.

## Controls
- Q1 / Q3: q shuffled across items (permutation of item identities in the q table, seed 0), same f / other ranks.
- Q2: transition rows shuffled across source items (seed 0).

## Bar (BRIEF_COMMON lever PASS, applied on the overall scale; warm scale also shown)
- dLB >= +0.3 pooled at >= 2 SE, positive on both round-2 splits (select and confirm);
- the control within 1 SE of 0 (vs missdecay);
- selected on days 1-3, confirmed on days 4-5;
- discounted gain quoted for 6 variants (+ the 22-variant reference discount of about 80 %).
- Safety: LB not below missdecay on either split.

## Selection (after the select run, `select.log`; before the confirm run)
Best select-split dLB per rule: Q1v2_repeatq_s20 (-10.49 +- 0.57 warm), Q2v2_markov_pastonly (-10.47 +- 0.53),
Q3v2_borda3_noq (-2.33 +- 0.32). All far below the bar on select already; confirm is run for the record.
