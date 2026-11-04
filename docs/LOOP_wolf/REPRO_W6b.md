# REPRO: W6b (P5 offset 0.034 x W6b) — exact rebuild recipe (wolf, 4 Nov 15:3x, verified)

**Shipped files:** `wolf_w6b_va.npy` md5 **f35f2475a633b589335e6cde140b00ae** (479,090 rows, pool `va_rowidx` order) and `wolf_w6b_ev.npy`
md5 **c5e21f228a028fa110815c31914d687e** (529,390 rows, `data/eval.npz` row order); on box-results (mirrored by box3) and in `docs/LOOP_wolf/out/`.
Inside P5 as `OFF += 0.034 * W6b` (each column already std 1 over its own side).

## What W6b is
User posterior predictive under a row-binary logistic joint model: P(click) = sigmoid(a_u + 5 u.v), u, v on the unit ball of R^8, every
impression a Bernoulli row, warm-up history clicks (h_ts < T0, deduped by (user, item, minute)) as positive rows; joint MAP by 4 outer
FISTA blocks (users, items, global a); posterior over (u, a_u) by importance sampling: vMF Laplace proposal around u_MAP (K 96, KS 0.7),
a_u ~ N(a, 0.5^2) per sample; predictive p = E_w sigmoid(a_u + 5 u.v). Two IS seeds (0, 1); mean of p over the seeds; column = std(logit p)
over that side's rows. Eval side: cut C7 = all train events, warm-ups = train histories h_ts < T0 plus eval histories strictly before their
own eval event, minus keys already in train warm-ups or labelled train clicks (fm_a2_joint's ev rule). Leak-free: labels only < cut.

## Exact (bitwise) rebuild — verified 15:3x: max |d| = 0.0 on va seed 0 and ev seed 0 vs the stored raw outputs
Inputs: data release `data-npz-2026-11-01` (train.npz / eval.npz), pool zip `agent-exchange/2026-11-01_adarsh-to-luka_r6_rg_pool.zip`
(main), and the two **joint-MAP caches** in `docs/LOOP_wolf/repro/`: `w6b_joint_c4.npz` md5 **660be7267bb855be8624d83654a13f86** (val),
`w6b_joint_c7.npz` md5 **c5c36a390c9a2a5721414ea60af9c2ee** (eval) (keys U, V, a). Builder `docs/LOOP_wolf/repro/wolf_logitpp_c568c02.py`
(= `docs/LOOP_wolf/diag/wolf_logitpp.py` at commit c568c02). Paths inside the builder: data `/home/user/cdev/data`, pool
`/home/user/cdev/adx/pool_rg/pool_r6_rg.npz`, OUTD default `/home/user/work/w6` (edit to your layout).
```
mkdir -p /home/user/work/w6
cp docs/LOOP_wolf/repro/w6b_joint_c4.npz /home/user/work/w6/logit_bl5_wf_s0.npz        # the builder loads logit_<TAG>.npz as its cache
cp docs/LOOP_wolf/repro/w6b_joint_c7.npz /home/user/work/w6/logit_bl5_ev_wf_s0.npz
for m in va ev; do for s in 0 1; do
  MODE=$m BL=5 SA=0.5 SEED=$s JSFX=_wf_s0 SFX=_wf_s$s python3 docs/LOOP_wolf/repro/wolf_logitpp_c568c02.py
done; done
python3 docs/LOOP_wolf/repro/wolf_avg.py wolf_w6b_va.npy /home/user/work/w6/w6_raw_bl5_sa0.5_wf_s{0,1}_va.npz.npy
python3 docs/LOOP_wolf/repro/wolf_avg.py wolf_w6b_ev.npy /home/user/work/w6/w6_raw_bl5_sa0.5_wf_s{0,1}_ev.npz.npy
```

## Full from-scratch rebuild (no caches) — reproduces to IS-noise level, not bitwise
Without the caches the builder refits the joint MAP from box1's start V (`wolfin_joint_b14_c4.npz` f7506170 / `wolfin_joint_ev_b14_c7.npz`
4646efce on box-results; themselves magpie's `tools/loop/mg_r101_f24pp.py` / `_ev.py` joint b14 from the K24 lw sphfit at that cut). The refit
matches the shipped fit's plug-in AUC exactly (0.77778) but differs at float level (torch reduction order with the thread count), which
moves the IS weights: rebuilt files md5 5993b169 (va) / ec4191f0 (ev), **corr with the shipped files 0.9929 (va) / 0.9946 (ev)**, the same as
the gap between two independent IS seed pairs (0.993). Board-equivalent, but use the cached-joint recipe for byte identity.
