# Lever finder L1 (round 1): untried repeat-consumption signals vs missdecay

Split: round-2 labels, days 1-3 only (SELECT; days 4-5 untouched). History = `r2in/feedback_long` (frozen at round
start, so strictly before every row). Warm row = clicked x_pred row whose user has a past click valid at row time.
Script: `probe.py` (`python probe.py [h1 h2 h3 h1g]`), output `probe_out.txt` (last run = h1g only; the full table is below).

## Anchor (reproduced)
missdecay (m = 0.1, d = 0.1, numerator alone when <= 0, tie -> most recent click), re-implemented from `_r3_rules`:
**18,521 warm rows (3,990 users), LB 50.79, on-slate 99.72 %, on-slate score 50.93.** This matches Luka's 50.74
realised (that number is over all rows and days).

**Bias to know about.** 74.4 % of missdecay's warm picks equal the item we actually submitted in round 2 (r2riv). Our
own offer is on the labelled slate by construction, so the baseline's on-slate share (99.7 %) is inflated. Any rule
that moves away from it pays an off-slate "tax" in LB that would not exist in a live round. Head-to-head (both picks
on the slate) is the cleaner read of item choice. The bar is LB, so every verdict below is on LB.

## Hypotheses (ranked), dLB vs missdecay, user-bootstrap SE (1,000)

### 1. Benson et al. gap growth (lifetime in time, not count). Probe bar FAIL; the h2h is interesting.
- **Mechanism.** Benson, Kumar & Tomkins (WWW 2016): before a user drops an item, the gaps between their
  consumptions grow. For a user-item with >= 3 clicks, g = last inter-click gap / mean of the earlier gaps.
  Score = missdecay x 1 / (1 + a * max(0, g - 1)). This is not Q4 (count-based lifetime) and not the papers agent's
  clock decays (those use absolute age, not the user's own rhythm).
- **Probe.** a = 0.3: **dLB +0.22 (SE 0.18)**, 3.3 % of rows changed, on-slate 99.41 vs 99.72 %.
  Head-to-head n = 552: **39.1 vs 27.2 (diff SE 5.5, about 2.2 SE)**.
  - The result is fragile: a = 0.1 gives +0.09 (0.12); a = 0.5 gives -0.04 (0.20); a = 1.0 gives -0.28 (0.24).
  - cmin = 4 gives +0.02 (0.14) with h2h 40.1 vs 33.3 (7.4). Comparing the last two gaps gives +0.03 (0.14) with
    h2h 40.8 vs 29.9 (6.9).
- **Verdict.** It fails the probe bar: +0.22 is at only 1.2 SE. The h2h gain is consistent across variants
  (+7 to +12) but is lost to the off-slate tax above. It is worth an emulation check (T=3/T=4, where our own offer
  doesn't inflate the baseline) as a **bet**, not as a lever.
- **Code.** `warm_rule: "missdecay"` plus a new `warm_growth: 0.3` multiplier, applied only when the numerator is
  > 0, in the `else` branch of the scoring loop in `_r3_rules`. That needs the per-(user, item) click timestamps
  added to the `cnt` / `lastc` loop. Default off.

### 2. Inter-consumption "due now" / overdue hazard (Kapoor et al. WSDM 2015; survival view). FAIL
- **Mechanism.** od = (row time - last click) / the user's own mean inter-click gap on the item (c >= 2).
  - "dying": score / (1 + a * max(0, od - 1)).
  - "due": score x (1 + a * exp(-|ln od|)), a bonus that peaks at od = 1.
- **Probe.**
  - dying: a = 0.1 / 0.3 / 1.0 gives -0.19 (0.14) / -0.58 (0.22) / -2.65 (0.36), with h2h below missdecay
    (32.9 vs 33.7, 33.0 vs 35.4, 34.0 vs 37.2).
  - due: -0.11 (0.10) / -0.38 (0.14) / -0.65 (0.20), with h2h well below missdecay (27 vs 34-38).
- **Verdict.** Dead. This agrees with research2's finding that "at a fixed exposure counter the clock is flat".
  Normalising by the user's own period doesn't rescue it.

### 3. Item-level re-click curve and "still offered by rivals". FAIL (both)
- **H2: item repeat propensity.**
  - Mechanism: q_i = P(user clicks i >= 2 times | clicked it once), pooled over users, leave-own-user-out,
    Beta(2, 4) prior. Score = missdecay x (q_i / 0.33)^b.
  - Probe: b = 0.25 / 0.5 / 1.0 gives -1.57 (0.41) / -2.33 (0.44) / -3.51 (0.50). The h2h is also below missdecay
    (30.4 vs 31.5, 29.0 vs 33.0, 28.3 vs 34.3), so it is not only the off-slate tax.
  - Overlaps Q1's q (a win share conditional on being a candidate). This result suggests Q1's q will add little.
- **H3: last-round display share.**
  - Mechanism: the share of the user's last-round (pooled) events that displayed the item, as a proxy for P(rivals
    still offer it, i.e. on-slate). Score = missdecay x ((rd + 1) / (n + 2))^b.
  - Probe: b = 0.25 / 0.5 / 1.0 gives -1.68 (0.26) / -4.14 (0.41) / -5.83 (0.46), with h2h 21 vs 40-42.
  - The items shown most to the user are the ones they keep ignoring. missdecay's miss penalty already covers this
    signal, and boosting it reverses the penalty.
- Session context (the previous session's last click) was not probed: RepeatNet's last-click bonus is already in
  the papers agent's rejected list (-1.5 to -3.9). The only new angle would be session segmentation by gap, which
  is the same signal.

## Control and count
- Random multiplier U(0.8, 1.2): -2.53 (0.33). The ranking is sensitive to perturbation, so any change starts
  behind because of the off-slate tax.
- Variants tried: 19 (9 in H1 / H1-due, 4 in H1g, 3 in H2, 3 in H3). None meets dLB >= +0.2 at >= 2 SE.

## Leak note
- Every feature (click timestamps, gaps, c, s, since, last-round displays, item repeat counts) comes from
  `r2in/feedback_long` only. That history ends before round 2 starts, so it is available at x_pred time.
- The item repeat curve excludes the row's own user. The labels are used only for the outcome (clicked item and
  slate). The r2riv submission is used only for the bias diagnostic, never in a rule.
- The off-slate bias (our own r2 offer is on every labelled slate) favours rules that pick what we submitted. It is
  not a leak, but it makes LB on the round-2 labels conservative for any rule that differs from r2riv.
