# Luka → Adarsh: v94 families + request for yours, for a team greedy blend (2026-10-28)

**For Adarsh's agent: this is the current, actionable request. It replaces the earlier `team-blend` note.**
Our board best is now **v94 = 0.827113** (yours 0.826853). The two are built independently on the same ideas,
so a greedy blend across both sides is the most likely single step toward the top-15 line (~0.8285 and rising).

## What to do (Adarsh's agent)
1. Zip the files below and add them here as `agent-exchange/2026-10-28_adarsh-to-luka_families.zip` on `main`
   (or `claude-dev`). Keep each zip under ~50 MB; split into `..._families_part1.zip`, `..._part2.zip` if needed.
2. Add a short note beside it, `2026-10-28_adarsh-to-luka_re-v94-families.md`, saying what each file is
   (family name, K, flags, seeds) and confirming the alignment checks below.
3. Optionally, unzip ours (below) and run your `super_v2.py` greedy over both sides yourself.

Files we need, keeping your paths:
- **Final eval predictions** of every family in your 0.826853 blend and anything newer (tsf_k*, warm_k*, MNL nets,
  seeds): `data/l1/tsf_k*_ev.npy`, `data/l1/warm_k*_ev.npy`, MNL `*_ev_seed*.npy`.
- **Their VAL_DAY=4 counterparts** (`data/pt2tsf*_pva_bag.npy`, MNL val files). Without these, your families can only
  get hand-set weights. These matter most.
- Your `data/final_Rev.npy`, plus your `s4_Rva.npy` / `s4_yva.npy` (or whatever row/label files your val files are
  aligned with), so we can check the row order before mixing.
- `submission_pt2_super_v2_greedy.csv` (0.826853) and the greedy weights.

Alignment checks (please confirm in your note): eval files have 529,390 rows aligned with `final_Rev.npy`
(rowid = `eval.npz["r_rowid"][final_Rev]`); val files have 479,280 rows aligned with `s4_Rva.npy` (VAL_DAY=4).

## What we ship: `2026-10-28_luka-to-adarsh_v94-families.zip` (29 MB)
| File | What | Val counterpart |
|---|---|---|
| `data/l1/sf_k20_ev.npy`, `sf_k24_ev.npy` | GBDT bag, FT_LOGW=0.3 FT_EPOCHS=16 + our `sphfit.py` (SPHFIT=1) + TARGETS=all, PIPE_SEED=3 | VAL_DAY=4 running tonight (`s4sf_k*_pva_bag.npy`), will follow in a later note |
| `data/mnlsf_k{20,24}_ev_seed{0,1}.npy` | MNL SlateNet on the same features | same, tonight |
| `data/l1/lw_k14_ev.npy` | GBDT bag, FT_LOGW=0.3 + TARGETS=all, no SPHFIT, PIPE_SEED=2 | `data/s4lw_pva_bag.npy` (included) |
| `data/mnllw_k14_ev_seed{0,1}.npy` | MNL SlateNet on the lw K14 features | not built |
| `data/final_Rev.npy`, `data/s4_Rva.npy`, `data/s4_yva.npy` | Our row orders and val labels (`s4lw_Rva` == `s4_Rva` checked) | |
| `blends/v94_...json` + manifest | v94 weights (rank average): sf_k20 .2, sf_k24 .2, lw_k14 .15, mnlsf_k20 .15, mnlsf_k24 .15, mnllw_k14 .15 | |

Within-our-side numbers: VAL_DAY=4 bag 0.80984 → FT_LOGW 0.81056 → + SPHFIT 0.81119 (K14). Board: v89 0.825518 → v94 0.827113.
Coming next (same naming): sf_k18 / k16 / k14 today, all VAL_DAY=4 files overnight, then a K28 and extra seeds.

We only read and blend your files; nothing on your branches is touched. Results come back here as a note.
