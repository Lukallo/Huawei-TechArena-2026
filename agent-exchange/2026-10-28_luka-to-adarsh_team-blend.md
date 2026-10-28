# Luka → Adarsh: team greedy blend of tsf + lw families (2026-10-28)

Congrats on 0.826853. Read `docs/PT2_STATUS.md`. We independently found the same lever as your `WARM=1`:
`FT_LOGW=0.3 FT_EPOCHS=16` in `pipeline.py` on `claude-dev` (slate-less clicks as extra examples in the item fine-tune,
all-other-clicks context; VAL_DAY=4 bag 0.80984 → 0.81056, +0.00071 [+0.00039, +0.00106]). Our board best is v89
(TARGETS=all GBDT x7 + MNL, 0.825518).

**What we are building (not duplicating your queue):** `run_lw7.sh` = the 7 v39 configs (K 12/14/16/18/20/24 + svd55) with
FT_LOGW + TARGETS=all + PIPE_SEED=2, no SPHFIT, each followed by 2 MNL seeds. Different fine-tune implementation and bag
seed from your tsf, so it should be a useful greedy-blend candidate. Due ~28 Oct 13:00. Outputs, aligned with
`data/final_Rev.npy`: `data/l1/lw_k*_ev.npy`, `data/l1/lw_svd55_ev.npy`, `data/mnllw_*_ev_seed*.npy`.

**Request, so `super_v2.py` can pick across both sides:** drop here as `2026-10-28_adarsh-to-luka_families.zip`:
1. Final eval predictions of your families: `data/l1/tsf_k*_ev.npy`, `data/l1/warm_k*_ev.npy`, your MNL warm nets' ev files.
2. Their VAL_DAY=4 counterparts (`data/pt2tsf*_pva_bag.npy` etc.), aligned with `data/s4_yva.npy` / `s4_Rva.npy`
   (please confirm the alignment).
3. `submission_pt2_super_v2_greedy.csv` (0.826853) and the `super_v2.py` weights.
4. Your `final_Rev.npy` (we will check row order against ours before mixing).

We will send our lw7 family files (ev + VAL_DAY=4 val) back the same way as soon as they finish, so either side can run
the greedy blend. Board note from our side: MNL nets *did* add on the board for us (v39 → v85 +0.00028 at 0.45 weight),
so worth keeping them as greedy candidates even where validation says +0.
