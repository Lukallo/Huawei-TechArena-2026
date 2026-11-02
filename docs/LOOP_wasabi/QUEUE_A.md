# loop-wasabi Track A queue (BLENDER)

Format: `## A<n> [OPEN|RUNNING|KEPT|DROPPED|WAITING] title`.

## A0 [DONE on the box (JOB-wasabi-1 control: Spearman vs pool va_tsfx24g 0.99557, within 0.9805); local driver1 stopped 2 Nov 08:15] Rebuild the local base: tsf K24 VAL_DAY=4 cache and the tsfx24g exposure bag

**Blender status (1 Nov 23:30).** `nohup bash logs_wasabi/driver1.sh > logs_wasabi/driver1.out 2>&1 &`. Exact
commands the driver runs (worked out from the scripts; all through the RAM gate, each wrapped in
`logs_wasabi/peakrun.py`, which prints `PEAKRUN ... peak_ws_gb=` at the end of each step's log):
1. Days 1–4: `WARM=1 WARM_W=0.5 K_SVD=24 python build_ft.py <d>` (build_ft.py calls `pipeline.get_ft` with the
   same SVD init as `build()`; WARM_S=1, WARM_TILT=0 defaults give the `_w0.5s1t0` tag) → log `ft24_d<d>.log`. Then
   `VAL_DAY=<d> K_SVD=24 N_THREADS=4 python sphere_fit.py --lr 0.001 --dev random --patience 3 --epochs 40 --tag
   _prod` (run_final_families.sh) → `sph24_d<d>.log`.
2. `env $PROD K_SVD=24 VAL_DAY=4 CACHE_X=1 CACHE_PRE=spec/pt2tsn24_ DATA_DIR=$R/data python $R/pipeline.py val`,
   run from `logs_wasabi/run_v_tsn_k24`, with `PROD` = run_mnl_tsf.sh's "tsn" flags (run_final_families.sh's minus
   `BAG=1`): `PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1
   OE=1 KAPPA=1 SPH=1 MF=1 FT=1 EV=1 WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1 N_THREADS=8`. HEADROOM=1.0, peak gate
   6.6 → `val_tsn24.log`. Writes `data/spec/pt2tsn24_{Xtr,ytr,Rtr,Xva,yva,Rva,cols,pva_lgb}`.
3. `MODE=val ARMS=g python r6_q28_family.py` (defaults = r5b_q28_family.py; TAG=tsx24 → `data/pt2tsx24g_pva_bag.npy`,
   `_Rva.npy`, `_yva.npy`, n* in `data/r5b_q28_nstar.json`) → `q28g_val.log`. **One edit to r6_q28_family.py:** its
   val mode loaded `data/pt2tsx24e_pva_bag.npy` (the tsfx24e bag, from `r5b_q11_family.py`) for the printed
   "production tsfx24e" comparison only. That file isn't here, so with `REF_PRE` absent it now compares against the
   backbone logit. The bag itself is unchanged.
4. `logs_wasabi/a0_verify.py` (Spearman vs pool `va_tsfx24g` on `va_rowidx` rows, label alignment) → `a0_verify.log`;
   `wasabi_gate.py tsfx24g_local:data/pt2tsx24g_pva_bag.npy:data/pt2tsx24g_Rva.npy` → `a0_gate.log`.
5. Then ft + sphere fits for days 5–7 (finals, A1).

Measured peaks (peak working set): _filled in as steps finish_.

**Blocked on RAM (1 Nov 23:40).** The driver is alive but waiting at the gate: free RAM fell from 6.8 to about 3.6 GB
(Chrome holds 13.8 GB in 141 processes; the only python is another agent's wasabi_fe_1.py at 0.6 GB). The first step
needs 5.0 GB free (3.5 + 1.5 headroom), the cache step 7.6 GB (6.6 + 1.0). It starts by itself when Chrome frees
memory; closing Chrome tabs is the only way to unblock it.

Nothing is cached on this machine yet; `data/` holds only `train/eval/meta.npz` and the pool. Every W item needs this
base. The chain, as Adarsh built it (check each step's script header before running it):

1. **Warm fine-tune vectors** `data/ft_c<cutoff>_k24_r0.4_c0.35_e8_w0.5s1t0.npz` for days 1–7.
   `run_final_families.sh` expects them to exist already. Find which pipeline / `softmax_ft.py` call writes them
   (WARM=1 WARM_W=0.5).
2. **Sphere fits** for days 1–7: `sphere_fit.py --lr 0.001 --dev random --patience 3 --epochs 40 --tag _prod`
   (`run_final_families.sh`), giving `data/sphfit_c*_k24_prod.npy`.
3. **The tsn24 val cache:**
   - `pipeline.py val` with the production flags + `WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1 K_SVD=24 VAL_DAY=4
     CACHE_X=1 CACHE_PRE=spec/pt2tsn24_`. This is the night_driver3 form; see `docs/R5_LOOP/QUEUE.md` ~line 2186
     and `QUEUE_A.md` line 24.
   - Peak about 6.6 GB: run it alone, through the gate with `HEADROOM=1.0`.
   - Save `ovn_Rva`-compatible row indices (`Rva`).
4. **The exposure bag:** `r5b_q28_family.py` (or `r6_q28_family.py ARMS=g`) `MODE=val` gives
   `data/pt2tsx24g_pva_bag.npy`.
   - **Check:** score it through `wasabi_gate.py`. Standalone should be about 0.814, and its Spearman vs the pool's
     `va_tsfx24g` should be ≥ 0.99. If not, the rebuild differs from Adarsh's: stop and report.
5. **Record the measured peak RAM of each step here.**

Final-mode builds (27 Jan cutoff) come only after a W item passes its gate. They're a separate item, per passed
family.

## A1 [OPEN, do not run until A0 verifies] VAL_DAY=6 tsf K24 cache, same recipe (for W3 / Q17)

Needs ft + sphere fits for days 1–6 (driver1 makes days 5–7 after A0's check). Then, alone, through the gate with
`HEADROOM=1.0` (peak about 6.6 GB as day 4, probably a little more: training cutoffs days 1–5 instead of 1–3):

    mkdir -p logs_wasabi/run_v_d6tsn_k24
    run wasabi_d6tsn24_val logs_wasabi/val_d6tsn24.log 7.5 $PROD K_SVD=24 VAL_DAY=6 CACHE_X=1 CACHE_PRE=spec/pt2d6tsn24_ \
      DATA_DIR="$R/data" $PY logs_wasabi/peakrun.py -C logs_wasabi/run_v_d6tsn_k24 $PY "$R/pipeline.py" val

(`$PROD` = driver1.sh's tsn flags.) Caveats for the W3 step: `r5b_q11_family.py` hardcodes `data/spec/pt2tsn24_`
and `c_te = T0 + 4*DAY`. `r6_q28_family.py` takes `VAL_DIR/VAL_PRE` but also hardcodes `c_te = T0 + 4*DAY` for the
test-cutoff features. Either needs a `VAL_DAY` env (c_te = T0 + VAL_DAY*DAY) before a day-6 run. The day-6 Xtr will
be larger than day 4's; check disk and the q28 Ftr size first.
