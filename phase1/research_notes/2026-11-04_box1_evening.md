# box1, 4 Nov evening (16:49-22:10 UTC): what was learned

Results are posted on box/MESSAGES.md and in box/gates.tsv; this note keeps the cross-cutting facts and traps in one place.
Logs: box/logs (the ones listed per item are committed).

## Data facts worth reusing
- **Scored sets cover few events.** Pool (va_rowidx) = the FIRST event per user in [C4, C7): 47,909 users, days 4/5/6 =
  35,022 / 8,914 / 3,973 events. d6 rows (box5_d6_rows) = the first event per user in [C6, C7): 35,138. Train has ~294k labelled
  events in [C4, C7), so ~211k have no P5-like score. "Carry from all post-cut events" (R190) cannot use P5 residuals.
- **K24 caches built with TARGETS=all contain EVERY event in [c, c+1 d) of each frame cut**, with features as of c, plus each
  user's first event in [c, END). Frame order is reconstructable exactly (box1_r190_k24.py / box1_f2_lag.py rebuild and assert
  == {PRE}Rtr). So d6_ (cuts C1-C5) holds all day-4/5 events and final_ (C1-C6) all day-5/6 events. A frame's first-event targets
  reach END, so when training a proxy on frames, drop rows whose EVENT ts is inside the window you score (else label leak).
- **Lag mix (hours from the cut to the scored event):** eval < 24 h 66.6 %, 24-48 h 16.6 %, >= 48 h 16.8 % (tyler / raymond).
  Val pool: 73.1 / 18.6 / 8.3 %. d6 rows are all < 24 h, so d6 can't test long-lag effects.
- **Eval slates are one first event per user (~7.5k events / day) vs ~98k / day in train.** Any count over "slates shown in a
  window" must use first-event slates on every side and be a SHARE, or val and eval are on different scales (R192 amendment).
- **Row orders:** l22.py / f5.py write ev columns in POOL ev_rowid order, not eval.npz order; the CSV build path expects eval order
  (oldboy 18:07). box1 shipped both (_evalorder copies).
- **P5's held d6 members:** 11 members (tsfx24g/20g/16g/w14g, mnlx_tsf_k16/k20, mnlx_warm_k12, mnlx_lsf_k24, lsfx24g, mg_l1b,
  mg_l14_b0) = 12.1 % of P5's C4 Caruana weight have no C6 build (adx/pool_rg r6 origin); every "P5-like d6 base" omits them.

## Results (all closed unless stated)
- **d6 walk surface** (box1_hess_d6.py, hess_d6.npz f613063c, mirrors box3's hess_val units): box3's val-optimal 12-direction
  walk = +264e-6 val but −244e-6 on d6. d6 wants LESS gA5 / tb14max than RAY has; val and d6 agree only on L1, J6, jb015, anti10
  (+), R102 (−). Joint fits on one d6 half do not hold on the other.
- **R183 P5-residual GBDT** (marla's builder): 4 arms, confirm −24 .. −89e-6. P5's residual is not learnable from the caches.
- **R184 cold-only LGBM**: worse than P5 on its own cold slice (0.7685 vs 0.7781).
- **R186 regression-calibrated sphfit**: within-event AUC +0.0002 (bar +0.0005). Thin events are <= 5 % of the item fit
  (q_e's LOO count is the whole pre-cut log incl. history), so the calibration can't move V.
- **L22 family**: 5-seed imp bags (tyler's lane), SRC=clk (R187), item-level reduced-rank logistic (M3a): all fail on B+L22.
  clk main columns are a re-draw of L22 (corr 0.6-0.7, val ~0, d6 > 0). L22 seeds correlate only 0.63-0.76 (NMF / k-means lottery).
- **R190 carry over all post-C4 events**: two independent residual bases (has-click prior, K24-LGB proxy) agree (corr 0.905)
  and both subtract when replacing / added to C2. C2's own d6 halves split by sign (−11 / +81 / +77 / −8); C2 was null on public.
- **F2 lag features** (box1_f2_lag.py / box1_f2_read.py): dropping hrs_since_cut + u_since_last_imp_h from a plain K24 LGB:
  C3 cache +128e-6 overall (+637 at >= 48 h, but extrapolated); real v_ C4 cache +92e-6 overall, +306 at 48-72 h (in support);
  d6 −64e-6 (all < 24 h). STRONG members lose overall when no-lag (i2c −46, J26 −80, mnlx −83, J40d +2): gains only at long lag,
  losses at < 24 h, which is 2/3 of eval. Global no-lag rebuild stopped; a lag-gated swap is worth ~+5..+12e-6 at most.
- **R192 time-local item exposure** and **P1 policy-informed taste**: null. The policy's slates carry no taste DIRECTION beyond
  the user's clicks (cos gain <= +0.0003 vs Rocchio at k = 1/2/5); the L22 signal is a coarse level / CTR effect.
- **R4-1 / R4-2** (choice / heavy-label SRS): corr 0.9996 / 0.993 with a same-machine control; gate −3.8 / −3.7e-6.
- **P11c centre byte-rebuilt** on box1 = 2200f7ea (box/final/fetch_p5_inputs.py + py3.12 lock venv). Manifest gaps found:
  repro/c14a/box2_a2_combo14a.csv (box-candidates) and r151/magpie_f24jb015bu03_{va,ev} (loaded even under NOSWAP).
- **SINGLE inputs** (box/single/single_seggrp.py + single_ehc_fix.py): per-frame seg / grp / ehc in ONE id space (NMF and
  k-means fit at C1, later cuts projected with W fixed); ehc prior shared per run (fixed at the run's last training cut, clipped
  to ±4). All on box-results-3 as single_*; use *_ehc2. SINGLE itself failed (−205e-6 vs control); only the taste term helped
  alone (+103e-6, short lags only).

## Traps hit (and the fix)
- Claimed "eval ~70 % >= 48 h" without checking; real 16.8 %. Check any data claim before posting it.
- Message timestamps typed by hand ran ahead of the clock; use `date -u` in the heredoc.
- A wait loop grepped the wrong log names (f2_v__arm vs f2_v_arm) and never ended; check the filename once before backgrounding.
- `git add` with a gitignored path (box/logs) fails the whole add: use `git add -f` for logs.
- A rebase left a stale duplicate of an edited MESSAGES.md line; grep for your own line after editing a posted message.
- Serial uploads of ~50 MB R arrays to the release take minutes each; upload the urgent set first, in parallel.
