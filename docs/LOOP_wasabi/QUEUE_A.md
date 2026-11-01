# loop-wasabi Track A queue (BLENDER)

Format: `## A<n> [OPEN|RUNNING|KEPT|DROPPED|WAITING] title`.

## A0 [OPEN] Rebuild the local base: tsf K24 VAL_DAY=4 cache and the tsfx24g exposure bag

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
