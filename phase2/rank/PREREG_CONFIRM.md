# #91 confirmation on an independent split (Shaurya, 14 Nov 2026, written before it runs)

The git commit time of this file is authoritative: it was pushed before the confirmation run.

**Why:** the first check (`PREREG.md`, split B: fit 6–7 Jan, test 8 Jan) came out **void**. Its control,
permuted-rank weights vs no weights, landed at −1.02 SE against a required 0 ± 1 SE. Every other number favoured
rank weighting: the blend beat lane A by +0.0253 ± 0.0047 and #86's blend by +0.0093 ± 0.0042 slate_acc. The control
was too strict, because random weights are expected to do slightly *worse* than none. This run asks the question the
control was meant to ask: does the **ordering** of ranks carry the gain? It runs on a split the first check didn't
use.

Nothing from the first check is reused to decide this one. Same code (`eval_rank.py`, `run_rank.sh`), same scores,
same weights and metrics; only the split and the control change.

## Setup
- **Split A** (#91's): sort the round-1 input feedback by (timestamp, event_id), and let `t80` = the timestamp of
  event number ⌊0.8 N⌋. Fit on events with timestamp < `t80`, through the real path (`prepare.py` →
  `venue_offer.fit_model`, lane A defaults, seeds 0, 1, 2). Held out: the clicked slates with timestamp ≥ `t80`.
  Histories = clicks before `t80`, last 50.
- `r`, `w(r) = min(1, (r + 0.5) / 6)`, k (20 plain / 5 weighted), all scores (`A`, `R20`, `R5`, `Rw`, `B1`, `Bw`),
  slate_acc (primary), AUC (secondary), and the paired user bootstrap (1,000 draws, seed 0) are exactly as in
  `PREREG.md`.
- **New control** `Rw_perm20`: the rank-weighted CTR computed with r permuted across the fit events, once for each
  permutation seed 1–20. Its per-user hit counts are averaged over the 20 draws before the bootstrap.

## Decision rules (slate_acc)
1. **#91's bar, vs lane A as built:** PASS iff `Bw − A ≥ +0.010` and `> 2 SE`.
2. **Ship decision, vs #86:** propose replacing #86's CTR with the rank-weighted CTR iff `Bw − B1 > 2 SE`.
3. **Control:** `Rw − Rw_perm20 > 2 SE`, i.e. the rank ordering itself must carry a real gain. If not, rules 1–2
   are void.

Reported, not deciding: the first check's control (`Rw_perm − R5`, seed 1), `Rw − R20`, `Rw − R5`, `B1 − A`, and
everything by AUC.

## What follows from it
- Rules 3, 1 and 2 all PASS: propose, in a separate PR behind a setting (default off), rank-weighted counts behind
  #86's `item_ctr.json`. It ships only with #86's α decision, `test_solution`, `check_local` CHECK PASS and a review.
- Rules 3 and 1 PASS but rule 2 doesn't: #86 stays as gated, and this is reported as a finding for round 2+ refits.
- Rule 3 FAILS: rank weighting is DEAD for item CTR on round 1.

## Result (RESULT_confirm_A.txt): PASS on all three rules
Run after this file was pushed (f5a8d7d1). Split A: cut 1736329005, 79,998 fit events, 2,831 held-out clicked slates,
2,074 users. Before it, split B was rerun with the same code at its defaults and reproduced `RESULT_r1.txt` line
for line.

| slate_acc | delta | z | rule |
|---|---|---|---|
| Rw − Rw_perm20 | +0.0253 ± 0.0052 | +4.8 | rule 3 control: **PASS** |
| Bw − A | +0.0243 ± 0.0059 | +4.1 | rule 1: **PASS** |
| Bw − B1 | +0.0102 ± 0.0049 | +2.1 | rule 2: **PASS**, narrowly (AUC +0.0122 ± 0.0034, z 3.6) |

Reported: the first check's control `Rw_perm − R5` is −0.0103 ± 0.0056, negative again, as the post-hoc reading
in `PREREG.md` expected. `Rw − R20` is +0.0131 ± 0.0062.

**What follows (from the rules above):** propose rank-weighted counts behind #86's `item_ctr.json`, in a separate PR
behind a setting (default off). It ships only with #86's α decision, `test_solution`, `check_local` CHECK PASS and an
independent review. Rule 2 passed narrowly, and on one split, so the decision on swapping #86's CTR belongs to
Adarsh, Luka and marsellus.
