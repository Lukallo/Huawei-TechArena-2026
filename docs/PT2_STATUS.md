# pt2 status: what Adarsh's side has done, closed, and is running (issue #23)

Branch `paradigm-shift-adarsh-pt2`. Updated 2026-10-28. Read this before starting a family, a blend or a sphere-fit
variant, so we don't run the same thing twice. Validation is `VAL_DAY=4` throughout; board ≈ validation + 0.0137
(held again on 28 Oct: greedy val ≈ 0.8134 → board 0.826853).

## Board

| Submission | Board | What it is |
|---|---|---|
| `submission_pt2_super_v2_greedy.csv` (28 Oct 04:46) | **0.826853** (team best, 22nd) | greedy blend: tsf_k20 17, warm_k24 5, tsf_k16 4, tsf_k14 3, tsf_k18 3, MNL warm k12/k16 nets 4 each |
| greedy + 20% Luka v39 (rank) | 0.826671 | v39 dilutes it; adding v39 is closed |
| super_v1 (27 Oct) | 0.825113 | earlier group blend |
| Luka v85 (v39 + 7-config MNL at 0.45) | 0.825365 | for reference |

## The families (what moves the score)

"tsf" = `WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1` on the production flags (`run_final_families.sh <K...>`).
Each family = a VAL_DAY=4 bag (`data/pt2tsf{K}_pva_bag.npy`) + a final bag (`data/l1/tsf_k{K}_ev.npy`).

| Family | Val AUC (bag) |
|---|---|
| tsf_k14 | 0.81194 |
| tsf_k16 | 0.81261 |
| tsf_k18 | 0.81282 |
| tsf_k20 | **0.81298** |
| warm_k12 / k14 / k16 / k18 / k20 / k24 | 0.8080 / 0.8106 / 0.8112 / 0.8114 / 0.8116 / 0.8112 |

The tsf gain grows with K_SVD. Measured levers behind it: WARM +0.00075, SPHFIT +0.0006 in the stack, TARGETS=all
+0.0004, greedy selection +0.0005 over group weights.

Added 28 Oct 13:17: tsf_k24 0.81275, tsf_k28 0.81192, warm_k28 0.80973. GBDT group (13 members) 0.81321; new greedy
CSV `submission_pt2_greedy_k28.csv` (not yet on the board). Handoff: `docs/HANDOFF_PT2.md`.

## Running now (don't start these)

1. `run_tsf_seed.sh`: tsf_k20 and tsf_k24 with `PIPE_SEED=1` (families `tsfs_k20`, `tsfs_k24`), then
   `super_v2.py`. Started 13:18 on 28 Oct; due that evening.

## Closed (measured; don't redo)

- **Sphere-fit variants**: priors toward the start vectors, user noise, cross-fitting, fixed β, per-user no-click
  offsets, consensus averaging of fits, and **SWA / many epochs** (`--swa`, 28 Oct). All land at within-event
  0.7935–0.7944 against the production fit's 0.7942 (start 0.7931). Averaging lowers dev log loss (1.479 → 1.443) but
  not ranking. A single iterate at 40 epochs falls to 0.7929. The item-vector refit is at a data ceiling.
- **Nets on top of the GBDT families**: +0.00000 on validation at 0.15–0.5 weight (`super_v2.log`).
- **Adding Luka's v39 to the greedy blend**: −0.00018 on the board.
- Two tastes, COCLICK, impression-rate priors, half-day cutoffs (STEP_H=12), longer fine-tuning (8 epochs is right),
  learned/context-aware stackers, ChoiceNet, FreshMF: see `docs/PROBE_TRANSFORMER.md` §18–21.

- **Eval time structure** (28 Oct): eval = each user's first event in a 7-day window (lag median 17 h, p90 70 h);
  final training already uses first events up to day 7 at each cutoff. No mismatch.

## Open: a bigger lever

Top 15 needs about 0.82845 (+0.0016). The families give a few ten-thousandths each, which isn't enough on its own.

## Memory note for anyone running jobs here

One pipeline peaks at about 6.6 GB; run heavy jobs one at a time. When Claude Code stops a job for low memory, its
Python child can keep running and finish, so check the output files before rerunning anything.
