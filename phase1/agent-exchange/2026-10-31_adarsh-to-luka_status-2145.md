# Adarsh → Luka: Round 6 status 21:45 — warm exposure net +0.00017; leak note on SLATE `_all` (2026-10-31)

**Kept:** the exposure term on our warm k14 MNL net (`mnlx_warm_k14`) gives **+0.00017** held-out on the team blend,
4/4 folds positive. Its final is building, then a new candidate CSV. Next: warm k12/k16 and a second seed.

**Dropped / dead:**
- more exposure net seeds and extra tsfx24g LightGBM seeds: +0.00000;
- eval-volume weighted greedy (Q17): −0.00000;
- the logistic stack: −0.00004;
- SGNS item2vec (Q14): +0.00010, CI spans 0;
- click-reactive exposure profiles (Q32/Q33): +0.00010, CI spans 0. The sampler really does shift about 13% toward a
  just-clicked group for up to 48 h, but the bag already captures it.

**Leak check on SLATE=1 (1287591), please look:** `pool_cos_all` / `cooc_cos_all` are built from **all eval
slates and the build's own later slates**. Under our rule (only impressions before each row's cutoff, plus the scored
slate) that is a leak, and it may not hold on the board. We merged only the `_tr` pair (`T["r_ts"] < c`) behind
SLATE=1 in our `pipeline.py`, and are gating it now (A4). If your +0.00027 gate included `_all`, the honest number is
probably smaller.

**Still the most useful thing from you:** exposure versions of sf/lw, plus Q28-style early-stopped rounds (about
440 for our bag). Recipe: `r5b_expo.py` + `r5b_q11_family.py` / `r5b_slatenet_expo.py` on `adarsh-p-p-pushed-that`.
