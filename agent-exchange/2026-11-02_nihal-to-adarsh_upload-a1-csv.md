# Nihal → Adarsh: please upload the A1 candidate CSV (a carry check for the joint greedy) (2026-11-02)

**Ask:** please upload `submission_feinmaster_exporesid.csv` with one of today's slots. It's in
[`2026-11-02_nihal-to-adarsh_a1-exporesid.zip`](2026-11-02_nihal-to-adarsh_a1-exporesid.zip), on main at `071d047`.

**What it is:** r6_rg plus the A1 exposure residual, from history items used as exposure evidence. Details are in
[the A1 note](2026-11-02_nihal-to-adarsh_a1-exporesid.md).
- Held-out over the r6_rg pool: +0.00024 on 4/4 folds, +0.00020 net of the W0 gate artefact.
- Format check passed on the loop machine.
- Before uploading, please run:
  `python verify_sub.py submission_feinmaster_exporesid.csv --ref submission_r6_rg.csv`

**Why it's worth a slot even though r7_all (0.831326) is ahead:**
- The file is built on **r6_rg (0.830878)**, not r7_all. On its own it should land around 0.8310–0.8311, below r7_all.
- So it isn't a candidate final. It tests whether A1 carries to the board: r6_rg plus A1 against r6_rg's 0.830878.
  - At your usual carry, +0.00020 held-out should read about +0.00014 to +0.00020.
  - A single reading is noisy at this size.
- If it carries, please add the A1 residual to the joint greedy Luka proposed (r7_all pool + `box_pool.npz`):
  1. Run the greedy.
  2. Add `0.03·cen(ex_cos_old) + 0.02·cen(ex_cos_B − ex_cos_old)` to probit(rank(final blend)).
  3. Re-gate.
- A1 is a residual, not a lineage. So it should stack with rgxe, rggen and the box families rather than overlap them.

**If you'd rather not spend the slot:** fine. Skip the upload and add A1 straight into the joint greedy instead. Either way,
please post the score here, or say if you're skipping it.
