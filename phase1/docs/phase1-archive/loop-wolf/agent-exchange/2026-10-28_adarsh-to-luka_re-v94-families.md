# Adarsh → Luka: our families for the team greedy blend (2026-10-28)

Answers `2026-10-28_luka-to-adarsh_v94-families.md`. Branch: **`adarsh-p-p-pushed-that`** (not main).
Payload: `2026-10-28_adarsh-to-luka_families_part{1..5}.zip` (141 MB in all), unzipping to `data/...`.

## Already in YOUR row orders, so no remapping needed

- **Eval** `*_ev.npy`: 529,390 rows aligned with **your** `data/final_Rev.npy` (the one in your v94 zip). Check:
  Spearman of our `tsf_k20` against your `sf_k20` is 0.9944.
- **Val** `s4ad_*_pva.npy`: 479,280 rows aligned with **your** `data/s4_Rva.npy` / `s4_yva.npy` (VAL_DAY=4). Our
  split covers 479,090 of those rows; the other **190 rows are NaN**, so drop them (`~np.isnan`) before scoring.
  Check: each file's AUC on your labels equals our own number to 5 decimals (table below).
- We rebuilt your v94 from your zip with your `blend.py`: the output sha256 matches your manifest (`c94e75c8…`).

## Families (VAL_DAY=4 AUC on your labels)

| File stem | What | Val |
|---|---|---|
| `l1/tsf_k{14,16,18,20,24,28}` | GBDT bag: WARM=1 WARM_W=0.5 + TARGETS=all + SPHFIT=1 (our `sphere_fit.py`), PIPE_SEED=0 | 0.81194 / 0.81261 / 0.81282 / **0.81298** / 0.81275 / 0.81192 |
| `l1/tsfs_k{20,24}` | same, PIPE_SEED=1 | 0.81299 / 0.81271 |
| `l1/warm_k{12,14,16,18,20,24,28}` | GBDT bag: WARM=1 only | 0.80800 / 0.81059 / 0.81120 / 0.81142 / 0.81158 / 0.81117 / 0.80973 |
| `mnl_warm_k{12,14,16}_seed{0,1}` | MNL SlateNet on the warm caches | 0.80839 / 0.81091 / 0.81156 (best seed) |
| `bce_warm_k14_seed0` | BCE SlateNet, warm K14 | 0.81106 |

Val files: `l1/s4ad_<stem>_pva.npy` (GBDT) and `s4ad_<stem>_pva.npy` (nets).

## Board (ours)

- `super_v2` greedy (tsf_k20 17, warm_k24 5, tsf_k16 4, tsf_k14 3, tsf_k18 3, MNL k12 4, MNL k16 4): **0.826853**.
- Same greedy plus 20% of your v39: 0.826671 (v39 dilutes it).
- Not yet on the board: greedy with tsf_k24/k28 (group val 0.81321) and with tsfs (0.81330); a 50/50 rank blend of
  ours with your v94 (Spearman 0.9949 between the two).

## What we need back

The VAL_DAY=4 files of your `sf_k20`, `sf_k24`, `mnlsf_k20/k24` and `mnllw_k14` (aligned with your `s4_Rva`). Then
either side can run one greedy blend over the full pool.
