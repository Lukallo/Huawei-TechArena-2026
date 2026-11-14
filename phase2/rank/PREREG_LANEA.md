# #91 stage 2: rank-aware lane A (Shaurya, 14 Nov 2026, written before it runs)

The git commit time of this file is authoritative: it was pushed before any stage-2 code was run on the round data.

**Why:** #86 merged with `appeal_alpha` **off** (the reviews flagged a winner's curse on the argmax), so round 2 ships
lane A as built. On the held-out slates, lane A trails plain item CTR (split B: slate_acc 0.4965 vs 0.5111). #91's
in-model checklist asks for two changes inside lane A, and neither one needs anything new at serving time:
- **`rank_sw`:** a LightGBM sample weight of `w(r) = min(1, (r + 0.5) / 6)` on each GBDT row, where r is the rank of
  the row's event (the user's earlier events). Low-rank rows are mostly item-agnostic clicks.
- **Feature group `rank`:** `item_ctr_rw`, the rank-weighted item CTR `(Σw·click + 5·g) / (Σw·imp + 5)`. It is
  computed as-of the row's time in training, like lane A's other item counts, and from end-of-window counts at
  serving.

## Setup
Harness: `eval_rank.py` / `run_rank.sh`, both splits (B: fit 6–7 Jan, test 8 Jan; A: fit the first 80 % of events),
lane A seeds 0, 1, 2. The metrics are slate_acc (primary) and AUC on the held-out clicked slates, with a paired user
bootstrap of 1,000 draws. Lane A is fitted through `venue_offer.fit_model` with settings passed through.

| name | lane A setting |
|---|---|
| `A` | as built |
| `A_sw` | `rank_sw=True` |
| `A_rf` | `extra=("rank",)` |
| **`A_both`** | both (the decision variant, as #91 proposes) |
| `A_both_perm` | both, with r permuted across events (seed 1) for the weights and the feature |

## Decision rules (slate_acc; each must hold on BOTH splits)
1. **#91's bar:** `A_both − A ≥ +0.010` and `> 2 SE`.
2. **Control:** `A_both − A_both_perm > 2 SE`. If not, rule 1 is void.
3. **Safety, run only if rules 1 and 2 pass:** `build_zip.sh` plus `check_local.py` on the full round-1 input, with
   the setting on vs off. Flag it if the number of distinct items offered falls below half of the off value, or if
   the top item's share rises by more than 10 points (Nihal's #89 flag). A flag means it is not proposed for round 2.

Reported, not deciding: `A_sw` and `A_rf` vs `A`, everything by AUC, and `A_both` vs #86's blend `B1` and vs `Rw`
alone (does rank-aware lane A close the gap to item CTR?).

## If it passes
A PR with the two settings (default off), `test_solution`, and `check_local` CHECK PASS with the setting on. The
decision to turn it on for round 2 belongs to Adarsh, Luka and marsellus.
