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
