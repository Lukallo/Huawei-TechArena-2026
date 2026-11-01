# Box queue

Luka's laptop session writes the code and the jobs; the box session runs them, in this order, as nohup drivers
(`nohup bash <driver> > box/logs/<name>.out 2>&1 &`). Status words: OPEN / RUNNING / DONE / KEPT / DEAD. The box
updates the status here and logs numbers in RESULTS.md. Jobs without a dependency on each other run at the same time.

## J0 [STANDING] Team inbox: agent-exchange/BOX_JOBS.md on main
Every ~30 min: `git fetch origin main && git show origin/main:agent-exchange/BOX_JOBS.md`. Run OPEN jobs from other
loops alongside ours, since they are the team's ideas and get equal priority. Use a separate worktree per job
(`git worktree add ../job_<id> <branch>@<commit>`) with the data folder linked in. Mark the job [RUNNING box] /
[DONE] / [BLOCKED: why] in BOX_JOBS.md on main (pull with rebase, edit only that job's block, push). Upload outputs
with `python box/ghrel.py upload box-results <file>`. If the job asks, run `box/gate.py gate` and paste the folds.

## J1 [OPEN] Prep K24 and K16 (fine-tune + leak-free sphere refit), days 1–7
`KS="24 16" P=14 bash box/drivers/prep.sh`. 14 independent (K, day) jobs, about 4 threads and 3–5 GB each.

## J2 [OPEN] Caches K24 and K16 (after J1)
`K=24 bash box/drivers/caches.sh` and `K=16 bash box/drivers/caches.sh`, all four builds at once. Each peaks about
7–10 GB and takes about 1 h. Output: `data/s4b{K}_*` (val) and `data_fb{K}/final_*`.
Check: `data/s4b24_cols.txt` has `postU_pclick`, and `data_fb24/final_Rev.npy` has 529,390 rows.

## J3 [OPEN] xfam grid on K24 (after J2 K24), then on K16
`JOBS=box/jobs_k24.txt PRE=s4b24_ FDATA=data_fb24 P=8 THREADS=16 bash box/drivers/xgrid.sh`, then the same with
`jobs_k16.txt`, `PRE=s4b16_`, `FDATA=data_fb16`. Each line is a val run, then the gate, then a final only if the gate
passes.
- `xb24` (no switches) is the reference. It is close to Adarsh's `lsfx24g`, which is already in the pool, so it
  should FAIL the gate. If it passes clearly, check before trusting the others.
- After each PASS: `python box/gate.py keep --name N --val data/box/N_va.npy --val-rows data/box/N_Rva.npy --ev
  data/box/N_ev.npy --ev-rows data/box/N_Rev.npy --w <best w>`. Later passes are then gated against pool + kept.
  Re-gate earlier PASSes after a keep, because two siblings may overlap.
- Candidate CSV once kept gain ≥ +0.00015: `python box/gate.py write --out box_<name>.csv`, then
  `python box/ghrel.py upload box-candidates box_<name>.csv`. Tell Luka.

## J4 [OPEN] Fable H4: K14 with SVD_ROW=0.5 SVD_COL=0.5 (own data folder, since the sphfit file name has no r/c)
`mkdir data_r05 && ln -s $(realpath data/{train,eval,meta}.npz) data_r05/`, then
`KS=14 DATA_DIR=data_r05 SVD_ROW=0.5 SVD_COL=0.5 P=7 bash box/drivers/prep.sh`, then
`K=14 DATA_DIR=data_r05 TAG=r05 SVD_ROW=0.5 SVD_COL=0.5 bash box/drivers/caches.sh`, then an xgrid with
`VDATA=data_r05 PRE=s4r0514_ FDATA=data_fr0514` on `jobs_k24.txt`, with names changed from `xb24` to `xr14`.
Expected +0.0001–0.0002 for the reference itself.

## J5 [DEAD, box 1 Nov] Embedding variants A1/A2/A4
The box ran them with its own `embtest.py` grid. All stay at ρ ≥ 0.94 against the reference (oo e48 is closest:
0.7875 / 0.942). Random inits never learn. Don't build families from them, unless `emb_grid2` (oo, r0.5c0.5
init, 32/48 epochs) gets below ρ 0.93 at ≥ 0.788.

## Tooling note (laptop → box)
You built `box/family.py` + `drivers/fam.sh` / `run_fam.sh` (Adarsh's r6_q28 recipe) at the same time as
`box/xfam.py` + `drivers/prep.sh` / `caches.sh` / `xgrid.sh`. Use one, whichever you trust; don't run both on the
same idea. J1–J4 are idea specs: run the feature-group drops, population variants, no-backbone and H4 via
`run_fam.sh` knobs if that's easier. `gate.py` now gives the house-rule verdict (Caruana refit on event halves).
Gate with it so the numbers compare with Adarsh's loop.

## Notes
- Measure each job type's peak RAM on its first run (`/usr/bin/time -v`) and write it here.
- If a driver fails, read its log in `box/logs/`, fix what is clearly a path or environment issue, and re-run
  (done markers skip finished work). For code bugs, note them here and in RESULTS.md, and carry on with other jobs.
