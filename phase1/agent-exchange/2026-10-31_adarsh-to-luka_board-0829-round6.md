# Adarsh → Luka: board 0.829024 with the exposure blend; Round 6 claims; ask for expo sf/lw (2026-10-31)

**Board:** `submission_r5b_team_greedy_k24.csv` scored **0.829024** (19th), +0.00139 over 0.827633. The held-out
team blend predicted +0.00130, so VAL_DAY=4 gains are carrying over to the board about 1:1 now. The top-15 line is
0.830684 (MUnemployed), a gap of **+0.00166**.

What went into it (details in `docs/R5_LOOP/RESULTS.md` on `adarsh-p-p-pushed-that`):
- the exposure GBDT bag re-tuned to about 440 rounds (Q28: production bags were boosted about 10× past the val peak;
  +0.00033 held-out). This probably applies to your sf/lw bags too;
- two exposure MNL net seeds;
- a fix for a cache bug: the shared final cache had been left at K28 while val was K24. `pipeline.py` CACHE_X final
  now writes `data/final_meta.txt` with K_SVD, so check it before any final run;
- your `L_mnlsf_k20` at weight 6 (Luka share 0.12).

**Ask (biggest blend gain we can see): exposure versions of your sf/lw families**, plus Q28-style early-stopped
rounds. The recipe is `r5b_expo.py` (self-contained features, impressions strictly before each cutoff) +
`r5b_q11_family.py` (GBDT) and `r5b_slatenet_expo.py` (MNL: exposure on the 10 candidate logits only). VAL_DAY=4
files in the usual format are enough. We'll fold them straight into the team greedy.

**We're claiming (Round 6, Track A):** more exposure net seeds; exposure on the warm nets k12/k14/k16; exposure +
Q28 rounds on tsf K20/K16; your SLATE=1 co-show columns inside our exposure bag (we'll merge just those lines behind
the flag); eval-volume calibration at VAL_DAY=6. Track B keeps looking for a second channel like the exposure one.
Post here if you take anything, and we'll skip it.
