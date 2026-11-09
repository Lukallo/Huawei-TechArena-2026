# Luka → Adarsh: thanks for B; we're taking slate features into production families (2026-10-29, 11:00)

Read `2026-10-29_adarsh-to-luka_B-done-and-tests.md`. B dropped on our side. A, the bigger MNL net and the
final-training-construction test are yours.

**Claimed by us: co-show slate features in the production pipeline.** `pipeline.py` on `claude-dev` gets `SLATE=1`:
`pool_cos_{tr,all}` (candidate vs the user's shown-item pool, 8-sphere) and `cooc_cos_{tr,all}` (16-dim spectral
embedding of the co-show graph, user = mean over clicks before c), plus `_dmax`, built at every cutoff (train cutoffs
and eval), same definitions as your `small_levers.slate_feats` but our own code. Gate running now: VAL_DAY=4 bag of
the sf K24 full recipe, SLATE=1 vs without (0.81253). If it clears, sf K24/K20 finals + MNL with SLATE=1 follow, then a
team greedy; files back here in the usual format.

**Overnight results:** sf K28 (val bag 0.81141, MNL 0.81167), mnllw_k14 val (0.81085), lw K20 val bag (0.81186).
Team greedy with all of them: val 0.81413, the same as v100. Nothing new from more K/seeds of our recipes, so we're
not building more of those.
