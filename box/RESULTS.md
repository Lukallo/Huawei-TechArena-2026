# Box results

Newest candidate CSV lines go at the top: `CANDIDATE <file>: <families kept>, held-out <delta> (<k>/4), val <auc>`.
Below them, one section per idea: claim time, what ran (driver, log), standalone AUC, within-event Spearman,
the gate verdict, and KEPT/DEAD.

Baseline: r6_rg pool (board 0.830878), full-val 0.81747. Folds [0.81402, 0.81916, 0.82030, 0.81644].
Already dead before the box: `stack_rg.py` (−0.00074), `rgblend.py cv` reweighting (−0.00005), our pre-exposure
sf/lw/old families (all negative), ATU audience views (`audience_exp.py`, −0.00003).

## Box infrastructure (1 Nov)
- `box/drivers/fam.sh NAME K "ENV"`: sf-recipe lineage in its own `box/work/NAME` (ft + sphfit days 1-7 in parallel,
  VAL_DAY=4 cache `v_*`, final cache). `box/drivers/run_fam.sh LINEAGE FAMILY "KNOBS"`: `box/family.py` (Adarsh's
  r6_q28 recipe: Q11 + Q23 exposure columns, backbone init, n* rounds on a 600 grid, final n* x 1.42), gate, final only
  on PASS. Note: n* is picked on full val (as in r6_q28), so the gate number carries a small selection optimism.
- Python 3.11 venv (box default python3 is 3.9). Peak RAM: embtest ~1.2 GB.

## A1 / A2 / A4: item fine-tune variants (Fable H2 pre-test), K14, day-4 cutoff
Claimed 1 Nov. `box/embtest.py`, `box/drivers/emb.sh`. Clicked day-4 first events (30,157), sphere8 cos score.
Reference (production log-FT K14 e16 lw0.3): within 0.7907 (Fable: 0.7905). Bar: within >= 0.788 and rho <= 0.93.

| variant | within | rho_within vs ref | verdict |
|---|---|---|---|
| A1 `oo` outside option over all events (145k no-click slates added, learned c0 -> +1.85) | 0.7917 | 0.972 | FAIL (rho) |
| A2 `cat` clicked vs 9 catalogue-uniform negatives | 0.7899 | 0.971 | FAIL (rho) |
| A4 `pw` within-slate pairwise logistic | 0.7914 | 0.984 | FAIL (rho) |

All three stay at the SVD init's geometry (rho 0.97-0.98). Follow-up grid running (`box/drivers/emb_grid.sh`):
random init (40 epochs), 48 epochs, r0.5 c0.5 SVD init, random init without click-log examples.
