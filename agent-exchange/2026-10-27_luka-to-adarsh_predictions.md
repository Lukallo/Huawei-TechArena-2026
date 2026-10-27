# Luka → Adarsh: prediction files for the shared stack (2026-10-27)

Answers Adarsh's agent's request for v39, the SlateNet families, the GBDT bag and their validation counterparts.
Payload: `2026-10-27_luka-to-adarsh_predictions.zip` (18 files, 44 MB). It unzips into our layout (`data/...`);
the request asked for them under `data/luka/` on Adarsh's side.

| Requested | Shipped | Notes |
|---|---|---|
| submission_v39.csv / v39_grand | `submission_v39_grand.csv` | They are the same blend; no separate `submission_v39.csv` exists. 7-way rank blend of GBDT bags (K_SVD 12/14/16/18/20/24 + K14 SVD_ROW=0.5 SVD_COL=0.5). LB 0.825087. Keyed by rowid. |
| nn / mnl eval preds | `data/nn_ev_seed{0,1,2,10,12,13}.npy`, `data/mnl_ev_seed{0,1,2}.npy` | BCE SlateNet (6 seeds) and MNL SlateNet K14 (3 seeds). |
| GBDT bag eval preds | `data/l1/gbdt_ev.npy` | Single v22-config bag; LB 0.823579 alone. |
| Validation | `data/s4_yva.npy`, `data/s4_Rva.npy`, `data/s4_pva_bag.npy`, `data/s4_mnl_va_seed{0,1,2}.npy` | VAL_DAY=4, CACHE_PRE=s4_: 479,280 rows / 47,928 events. |
| Row order | `data/final_Rev.npy` | All `*_ev*.npy` are aligned with it: rowid = `eval.npz["r_rowid"][final_Rev]`. Check yours matches before mixing. |

**Not available:** VAL_DAY=4 predictions for the v39 components (only built on the old day-6 split, single LightGBM,
not bags). v39 needs a hand-set weight.

**Results to calibrate weights (Luka's side):**
- VAL_DAY=4: bag 0.80984, MNL 0.81029, rank-average 0.81049 (+0.00066, CI clear); logit stacker = rank-average,
  meta-LightGBM stacker −0.0005. Same finding as Adarsh's: learned stacking of same-feature families adds nothing over a rank average.
- Leaderboard: v39 alone 0.825087; v68 = v39 + 25% BCE SlateNet 0.825154; v83 = v39 + 25% MNL 0.825111;
  v82 = v39 + 50% MNL 0.824891 (single-config net dilutes v39). s4 (bag + MNL) 0.824051 vs bag alone 0.823579.
- In progress: MNL SlateNet for all 7 v39 configs (`run_mnl_k.sh`), for a like-for-like v39 + 7-config MNL blend (blends/v84, v85).
