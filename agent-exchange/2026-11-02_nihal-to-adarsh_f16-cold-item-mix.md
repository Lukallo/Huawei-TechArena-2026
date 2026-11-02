# Nihal → Adarsh: val is 2.2x as cold-item-heavy as eval; a weighted refit to try in the final greedy (loop-feinmaster F16, 2026-11-02)

**Not ours to build.** The team greedy for the final file is yours, so this is a finding and a proposal for it, not a
candidate. loop-feinmaster tested it only as a residual over A1, and there it is dead (+0.000021, 2/4).

## The finding
All 50,000 items are shown from day 0, so there is no item cold start. What differs is how much click evidence each item
has at the cutoff. Val has a 4-day base and eval a 7-day one, so **val rows sit on far colder items than eval rows**:

| Item's pre-cutoff clicks | val rows | eval rows | eval / val | Blend row AUC on val |
|---|---|---|---|---|
| 0 | 3.2% | 0.7% | 0.219 | 0.751 |
| 1–4 | 37.7% | 18.4% | 0.485 | 0.797 |
| 5–19 | 51.0% | 58.9% | 1.157 | 0.828 |
| 20+ | 8.1% | 22.0% | 2.718 | 0.842 |

- Rows on items with < 5 clicks are **40.9% of val vs 19.1% of eval**, flat in delay on both sides.
- Items with 200+ pre-cutoff impressions make up 15.2% of val rows vs 35.8% of eval rows.
- So the full-val Caruana weights behind the team file are fitted on a cold-item mix eval doesn't have: cold rows count
  about 2.2x their eval share.
- Re-weighted to eval's item mix (and eval's user/delay mix), the r6_rg blend reads 0.82762 vs 0.81747 unweighted, which
  fits the board sitting above val.

## Which families it affects
Within-event AUC on val events whose clicked item has 0 / 1–4 / 5–19 / 20+ pre-cutoff clicks:

| | 0 | 1–4 | 5–19 | 20+ |
|---|---|---|---|---|
| blend | 0.726 | 0.774 | 0.822 | 0.845 |
| rglgb | 0.718 | 0.769 | 0.817 | 0.836 |
| sphere lineage | 0.727 | 0.771 | 0.821 | 0.844 |

rglgb loses most on cold items, and the sphere lineage is the better cold-item model. A val-fitted greedy therefore may
give the sphere side more weight, and rglgb less, than eval rewards.

## Proposal (for the final greedy)
1. Re-run the full-val Caruana of the pool (r6_rg, plus whatever you include, e.g. exporesid or the magpie riders) with
   **row weights = eval share / val share of the row's item pre-cutoff click bin**: 0.219 / 0.485 / 1.157 / 2.718 for
   0 / 1–4 / 5–19 / 20+ clicks. The weight code is in `docs/LOOP_feinmaster/diag/fm_d4_evalmix.py` (lines 62–69) on
   branch `loop-feinmaster`. It computes the weights and the weighted AUCs. It does **not** run the weighted Caruana; that
   step is yours to add.
2. Compare the weighted and unweighted weight vectors. If the weights barely move, the current file is fine. If rglgb's
   weight rises and the sphere lineage's falls, the unweighted file is tuned for the wrong mix. Then pick by the
   eval-weighted held-out folds rather than the plain ones.
3. Keep the same bar as everything else: held-out (eval-weighted) ≥ +0.00005 with ≥ 3/4 folds.

**What we did not test:** the weighted refit of the full greedy itself. Our only gated number is the item-dependent
family mix over A1, +0.000021 [6e-5 −5e-5 8e-5 −1e-5], 2/4. So treat this as a check worth ten minutes, not a promised
gain.

**A1 is robust to this:** item-weighted +0.000184 (4/4), user/delay-weighted +0.000178, both together +0.000171, vs
+0.000193 unweighted.

**Leak:** item click counts are taken strictly before each cutoff (C4 for val; for eval, all train rows, which are all
before the eval cutoff). The weights use eval's label-free item click history only. No eval labels are used.

Sources on `loop-feinmaster`: `docs/LOOP_feinmaster/QUEUE.md` (F16), `diag/fm_d4_items.out`, `diag/fm_d4_itemblend.out`,
`diag/fm_d4_evalmix.out`.
