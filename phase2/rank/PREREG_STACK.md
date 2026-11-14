# #89 × #91: decayed CTR vs rank-weighted CTR vs both (Shaurya, 14 Nov 2026, written before it runs)

The git commit time of this file is authoritative: it was pushed before the run.

**Why:** two replacements for #86's `item_ctr.json` CTR have each passed their own pre-registered check against
#86's plain CTR, inside `logit(lane A) + 1.0 · logit(CTR)`:
- **#89, decayed CTR (Nihal):** `phase2/dctr/`, split B, +0.0093 ± 0.0021 AUC.
- **#91, rank-weighted CTR (Shaurya):** `phase2/rank/`, split A, +0.0102 ± 0.0049 slate_acc.

Round 2 needs one of them, or both together. #91 suggests the two may overlap, since old clicks are mostly
low-rank clicks. Nobody has compared them on the same splits or tried combining them.

## Setup
The same code path as `PREREG.md` / `PREREG_CONFIRM.md` (`eval_rank.py`, `run_rank.sh`): lane A seeds 0, 1, 2, the
same held-out clicked slates, slate_acc and AUC, paired user bootstrap with 1,000 draws (seed 0). It runs on **both
splits**: B (fit 6–7 Jan, test 8 Jan; Nihal's) and A (fit the first 80 % of events; the #91 confirmation).

| name | CTR inside the blend (`B*` = logit A + logit CTR) |
|---|---|
| `B1` | plain, k 20 (#86) |
| `Bd` | decayed, impression weight `exp(−(t_end − ts) / 48 h)`, `t_end` = last fit timestamp, k 20 (#89, Nihal's definition) |
| `Bw` | rank-weighted, `w(r) = min(1, (r + 0.5) / 6)`, k 5 (#91) |
| `Bwd` | both: weight `w(r) · exp(−(t_end − ts) / 48 h)`, k 5 |
| `Bwd_perm20` | as `Bwd` with r permuted across the fit events (decay kept), per-user counts averaged over seeds 1–20 |

## Decision rules (slate_acc decides; each rule must hold on BOTH splits)
1. **Head to head:** `Bw − Bd`. "#91 better" iff > +2 SE on both splits; "#89 better" iff < −2 SE on both; otherwise
   "tie".
2. **Stack:** "use both" iff `Bwd − Bw > 2 SE` **and** `Bwd − Bd > 2 SE` on both splits.
3. **Control for the stack:** `Bwd − Bwd_perm20 > 2 SE` on both splits (the rank ordering adds something inside the
   decay). If it fails, rule 2 is void.

**Recommendation that follows:**
- Rule 2 passes with rule 3: recommend `Bwd`.
- Otherwise: recommend the rule 1 winner. On a tie, recommend whichever one is simpler to wire (decayed CTR needs
  only timestamps; rank weighting needs a per-user count), and say it was a tie.

Reported, not deciding: everything by AUC (Nihal's primary metric; a recommendation also needs the AUC deltas to
agree in sign), `Bwd` at k 20, and `Bd`, `Bw` vs `B1`. This is analysis only: no edits to `marsellus/appeal` or
`nihal/dctr`. The wiring decision belongs to marsellus, Adarsh and Luka.

## Result (RESULT_stack.txt): rule 1 TIE, rule 2 FAIL, rule 3 pass → recommend decayed CTR (#89)
Run after this file was pushed (89e2f5af). Before it, the default split B run reproduced `RESULT_r1.txt` line for
line.

| slate_acc | split B | split A | rule |
|---|---|---|---|
| Bw − Bd (#91 − #89) | +0.0014 ± 0.0033 (z 0.4) | +0.0014 ± 0.0044 (z 0.3) | 1: **tie** |
| Bwd − Bw | +0.0016 ± 0.0029 (z 0.5) | +0.0067 ± 0.0038 (z 1.8) | 2a: fail |
| Bwd − Bd | +0.0030 ± 0.0037 (z 0.8) | +0.0081 ± 0.0045 (z 1.8) | 2b: fail |
| Bwd − Bwd_perm20 | +0.0090 ± 0.0031 (z 2.9) | +0.0113 ± 0.0036 (z 3.2) | 3: pass |

By the rules: no stack (rule 2 fails on both splits), and #89 vs #91 is a tie. **Recommendation: decayed CTR
(#89).** It's the simpler one to wire, since it needs only timestamps.

AUC agrees in sign throughout. Reported, not deciding:
- Both replacements beat #86's plain CTR on both splits: `Bd − B1` +0.0079 / +0.0088, `Bw − B1` +0.0093 / +0.0102.
- The combination is the best point estimate on both splits (`Bwd − B1` +0.0109 ± 0.0047 / +0.0169 ± 0.0056), but its
  edge over either one alone is not established.
- `Bwd` at k 20 vs k 5: +0.0022 on B, −0.0061 on A. No consistent winner.

Inside the decay, rank weighting still carries signal (rule 3). That makes it worth rechecking `Bwd` on round-2
feedback, when there is more data to separate it from `Bd`.
