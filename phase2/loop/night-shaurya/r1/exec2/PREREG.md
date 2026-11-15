# E2 PREREG: Q4 (count lifetime / boredom hazard) and Q5 (gap growth), as multipliers on missdecay

Written 15 Nov, before any run of these rules. Baseline = missdecay (m 0.1, d 0.1, tie -> most recent click). Both rules
multiply missdecay's score only when it is > 0; ties still -> most recent click. All inputs come from the history
before the held-out time (round-2: `r2in/feedback_long`, frozen before the round; emulation: events before day T).

## Rules
- **Q4 (boredom hazard by count).** For item i and the user's own click count c on it:
  r_i(c) = P(another user's count >= c+1 | count >= c) on item i, leave-own-user-out, Beta-smoothed with kappa = 10
  toward the all-item curve g(c) (c capped at 20 for g). Multiplier = (r_i(c) / g(c))^b. An item whose population
  usually stops being re-clicked at the user's count ("past its lifetime") is down-weighted, one that keeps going is
  up-weighted. Settings: **b in {0.25, 0.5, 1.0}**.
- **Q5 (gap growth, Benson et al. 2016).** For a user-item with >= 3 clicks: x = last inter-click gap / mean of the
  earlier gaps (floor 1 h); multiplier = 1 / (1 + a * max(0, x - 1)); else 1. Settings: **a in {0.1, 0.3, 0.5}**
  (L1's probe: a = 0.3 best on r2 days 1-3; that is selection evidence only).
- Variant count: 3 + 3 = 6 in this executor (plus L1's 19 earlier probes; Q5 inherits L1's 4 gap-growth variants,
  so Q5 is counted as 3 + 4 = 7 tries, Q4 as 3).

## Selection (select split only)
- Select split: round-2 days 1-3 (scorer `r0/analyst/score_warm.py`) and emulation T=3 (`run.py`).
- Pick per rule the setting with the highest round-2 days 1-3 dLB; tie-break (within 0.05) by h2h difference.
  The emulation T=3 is reported but does not decide (see AMENDMENT).
- The chosen setting is appended below before the confirm run.

## Confirm (run once)
- Round-2 days 4-5 (deciding) and emulation T=4 (secondary), chosen setting per rule + control.
- **Control:** the multiplier values permuted across the user's clicked items within the user (fixed seed per user).
  Expected within 1 SE of 0 on dLB.

## Bars (BRIEF_COMMON)
- **Lever PASS:** dLB >= +0.3 pooled (round-2 select + confirm) at >= 2 SE, positive on both round-2 splits; control
  within 1 SE of 0; discounted gain quoted (about 80 % at ~22 tries; at 6-7 tries I use ~90 %).
- **BET** (gain only in head-to-head): report EV (live EV = h2h gain spread over all warm rows, i.e. the sum over
  both-on-slate pick-differs rows of (new hit - missdecay hit) / all warm rows), SE, P(gain > 0) from the user bootstrap
  (1,000), and the worst case (2.5 % bootstrap quantile of dLB, and the dLB itself). Code step 3 only if PASS, or BET
  with P(gain > 0) >= 0.9 on both confirm splits, where "gain" = live EV on round-2 days 4-5 and dLB on emulation T=4.
- **FAIL** otherwise, or if round-2 days 4-5 dLB is below -1 SE (safety: LB not negative).

## AMENDMENT (15 Nov, before any confirm run; orchestrator correction)
Round-2 labels are the PRIMARY yardstick; round-2 days 4-5 is the deciding confirm split. The emulation is reported
only: the analyst and E1 found it ranks warm rules backwards (missdecay loses 4.2 to most-clicked at T=4 in the
emulation, yet beats it by +4.88 (SE 0.44) LB and +21.7 h2h on round 2, because round-1 slates rarely contain picks
the field doesn't share). The P(gain > 0) >= 0.9 gate for step 3 therefore applies to round-2 days 4-5 (live EV and
dLB not below -1 SE); emulation T=4 is shown but cannot pass or fail a rule.

## SELECTION (15 Nov, from r2_select.txt / out_select.txt; before the confirm run)
- Anchor reproduced: emulation T=4 most-clicked = n 6,065, on-slate 93.06, LB 53.69. My round-2 scorer (run.py) and
  score_warm agree to the digit on days 1-3 (missdecay 50.79 on 18,521 rows; every variant identical).
- Q4: b = 0.25 (r2 d1-3 dLB -1.35 +- 0.39, the least bad; all three are below the probe bar). Q5: a = 0.3 (dLB
  +0.22 +- 0.18, h2h +12.0 +- 5.5, live EV +0.36 +- 0.17). Confirm = `python r2sw.py confirm Q4=0.25 Q5=0.3` and
  `python run.py confirm Q4=0.25 Q5=0.3`, run once.
