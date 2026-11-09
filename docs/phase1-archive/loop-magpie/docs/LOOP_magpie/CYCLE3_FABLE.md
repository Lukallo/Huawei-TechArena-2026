# CYCLE 3 / Fable (magpie-fresh-eyes, 3 Nov 2026 ~02:30 UTC): the within-event ORDER is the one structural lever left

Target (coordinator): 0.833 on the board by 06:45 UTC = +0.0007..+0.0009 honest val over combo9 (val 0.81893; combo8 board
0.832342, 15th 0.832601). Read-only: INSTRUCTIONS, LOOP_CLAIMS (main), box/RESULTS + QUEUE J1-J39 + MESSAGES (claude-dev),
box/pretest.py (claude-dev), research_notes, feinmaster diag code + .out (fm_d1_between, fm_d2_*, fm_d4_*), Adarsh R5
r14/r15/Q18/Q29/Q48, local BIGSTEP / PANEL / AUDIT / CYCLE1* / CYCLE2*, `tools/loop/mg_c2_pretest.py` with the uncommitted
2b diff and the five `work_c2/pretest_c2b*.log`. No compute, no git writes.

## 0. Where +0.0003 or more can still come from (and where it cannot)

- Between-event: closed at every scale. B2 (lambda* 1.0, S_e has-click 0.673, cohorts calibrated), F4 (P(any) residuals
  -0.00000, within/between scale g = 1.0), D2a (g_c per h_len / u_imp / delay all 1.0), D2c (user-rate temperature 1.0),
  D2b (delay x h_len has-click residuals 0/4; far split 72-144 h has-click 0.641 vs extrapolated 0.634), Q41/Q43/Q48/T6.
  The has-click oracle is +0.075 but every estimator of it sits at the posterior ceiling (F3 1b, FB2.1).
- Within-event: the oracle is +0.134 global, combo9's within-all AUC is ~0.8067, and NOTHING in the stack was ever trained
  for within-event order: every family is a binary GBDT or an 11-way net whose output is read as a row score, and the blend
  weights are one Caruana weight per family trading its between skill against its within skill. The pool -> combo6 step
  shows the conversion rate at stack scale: within-all +0.00124 came with global +0.00133.
- Cycle 2b's logs (`work_c2/pretest_c2b*.log`) settle the cycle-2 mechanism and point at the lever. `proj` (keep the event
  sums S_e, take shares from the residual GBDT) equals `plain` on every arm: K within-all +0.00028, global -0.00006 / -0.00005;
  Kk +0.00035, -0.00004 / -0.00003; NB +0.00041, +0.00005 / +0.00007; P +0.00014, -0.00007 / -0.00005 (combo6 and combo8
  bases, seed and fold-salt reruns agree). So freezing the event SUMS recovers nothing; the columns lose globally because
  they change the share MAGNITUDES (a confident rare item gets an extreme share in every event it appears in, including the
  37% all-negative events and the ~94% of events where it is a negative). The within-event ORDER gains (+0.0003..+0.0005
  within-all, +0.004..+0.006 in-cohort) are real and were never isolated from the magnitude changes.
- Exact accounting for an ORDER-ONLY transform (permute each event's base values among its rows; values untouched): the
  multiset of values per event is unchanged, so no-click events contribute exactly 0 to any AUC change, and for a clicked
  event whose positive moves from the base's r-th largest value v(r) to the r'-th,
  dAUC x (P x N) = sign(r - r') x [#negatives in all events with value strictly between v(r') and v(r)] + [#positives with value between them].
  Every within-event promotion of a positive is a global gain, every demotion a global loss, nothing else moves. F4's within
  oracle (+0.134 for +0.195 within-all, 0.69 per unit) is the extreme case; marginal re-rankings convert at 0.3-0.7.
- Not on any dead list. F4(d)'s "two-component greedy" (-0.004) decomposed RANKS: event component = rank of the event mean of
  ranks (has-click AUC 0.549 vs the blend's 0.673 log-sum-exp), within greedy on centred ranks, g picked 3 of a 0.5-3 grid on
  the train half: it destroyed the between side by construction and kept no values. B2 scanned lambda on the blend's own S_e.
  D2a/D2c scale the within SPREAD. Q18, L24, Q29, stack_rg, the cycle-2b `proj` and `mix` arms all change values. Luka's
  `rank_exp.py` (29 Oct) multiplied a standalone lambdarank softmax by the v9 blend's P(any) (values again, 0.80x stack).
  B17 put an 11-way MNL with the outside option INTO a family's objective (between side destroyed, -0.0002..-0.003). No test
  has kept the blend's per-event values and changed only the order. The dead "lambdarank / listwise" entries all read the
  within model's output as a VALUE (r14 xendcg even used cross-event groups); the order-only read-out is what makes a
  within model usable at all.

## 1. Structural hypotheses (plausibly >= +0.0003 as a residual over combo9), box1 pre-tests first

### S1. A dedicated WITHIN-event model on the all-blocks frame, read out order-only onto combo9's values
- **Mechanism.** Train a learner whose only objective is the within-event order on the richest frame we have (J18's: all 141
  production columns + L1/L14 + exposure + expoB + G6, TARGETS=all frames; `box/drivers/box2_J18_RECIPE.md`), i.e. a 10-way
  conditional logit over the clicked events (rows contiguous by event): LightGBM custom objective grad_j = softmax(s)_j - y_j,
  hess_j = q_j(1 - q_j) (floor 1e-6), lr 0.03, 63 leaves, min_data 300, 4 seeds x 600 rounds (J18's bag size); 37% no-click
  events dropped from the fit (they carry no within-order information under the generator). Final score = combo9's eval
  values re-ranked within each event by this model (order-only). Between-event behaviour, B2, calibration: untouched.
- **Why it can be large.** Within-all AUC: best single family ~0.8053 (J18), blend 0.8067 (+0.0014 from averaging). A model
  that spends all 600 rounds x 4 seeds on within contrast with every block present is the first within-trained object on
  this frame; B17's m=1 arm (the nearest thing) was never evaluated within-event because its between side was wrecked.
  If it beats the blend's within order by +0.001 within-all, the identity gives +0.0003..+0.0007 global. If it only
  matches it, the ORDER BLEND in S2 still gains from averaging a decorrelated within source.
- **Expected:** +0.0001..+0.0006 global; P(>= +0.0003, 4/4) ~0.15, P(>= +0.0001) ~0.4. Risk: the base's peaked profile
  encodes the base's confidence in ITS top pick; handing that value to another row overstates confidence. The soft arm
  (order from log q_combo9 + lam x f, lam in {0.5, 1, 2}) and the flattening guard (S2) bound that.
- **box2 / osprey pre-test (the J18 worktree already has the frame; ~40 min at NSEED 2, NR 600).** In `mg_head.py` STEP=head
  add `OBJ=cl`: keep rows of clicked events only (`y.reshape(-1,10).max(1) == 1`, rows are event-contiguous in the cache's
  Rtr order: assert), `init_score = 0`, `fobj` as above, predict the raw score on Rva/Rev. Command (box2's J18 worktree):
  `OBJ=cl MNL=0 NSEED=2 NR=600 bash box2_j18_head.sh val box2_j18g6cl EXPO_EXTRA=expoBg6_val.npz` -> `box2_j18g6cl_va.npy`
  + `box2_j18g6_Rva.npy`. Then on box1, with `box/mg_c3_oproj.py` (section 3): order-only onto combo9, and
  `python box/pretest.py --name j18cl_oproj --val box/work/c3/oproj_j18g6cl_va.npy --weights 0.05,0.1,0.3,0.5,1`.
  Read: the `share 1` line (= the re-ranked file itself) and the house line. Also print within-all AUC of the CL model alone
  vs combo9 (`mg_c3_oproj.py` prints it) and the promotions/demotions of the clicked row.
  **PASS:** share-1 delta >= +0.0003 (4/4) -> build the final on the J18 final frame (NR 850 x 4 seeds, `OBJ=cl`), eval
  re-rank of combo9's CSV in `box2_combo.py` (one `oproj` call after the a2-form), honest nested as usual (the order is fitted
  on nothing in the val set, so the direct delta is honest; only S2's weights need the train-half fit).
- **Leak status:** J18's frame and rule (columns < each row's cutoff + own slate; labels of the training block only).

### S2. Order-only blend of every within source (families, strong singles, S1, the cohort residual), values = combo9's
- **Mechanism.** combo9's Caruana weights are a between/within compromise. With the values frozen, refit a SEPARATE weight
  vector for the within order: order = sum_f w_f c_f, c_f = the member's within-centred probit rank, candidates = combo9's
  members + the strong singles that failed as additions because their between-event information duplicates the pool
  (J26c 0.8176, J13 rgx-K24 0.8166, B15 config pair, J22 twins, rgxg6l1 when it lands) + S1 + the cohort-column residual
  (2b's NB / Kk arms). Weights by a conditional logit on the clicked train-half events (seconds) or Caruana on
  AUC(oproj(order)) (24 steps; each step = one re-rank + one AUC, ~0.4 s).
- **Why it can be large.** Every strong single that "adds nothing" at rho 0.965-0.97 is a within source whose between side is
  a duplicate; the order blend uses only the part that is not duplicated. The per-member "within-swap" table (AUC of
  combo9's values under member f's order, minus combo9) says before any fit how much of the blend's within is mis-weighted.
- **Expected:** +0.0001..+0.0004 global (with S1 inside; +0.00005..+0.00015 without); P(>= +0.0003) ~0.15.
- **box1 pre-test (~20 min; all inputs on box-results or box1).** `box/mg_c3_oproj.py --base box/work/combo9/combo9_va.npy
  --members <name>=<va>[:<Rva>] ... --fit cl --out box/work/c3/` prints the within-swap table and writes
  `oproj_blend_va.npy` (order fitted on each house train half, applied to the test half: honest), then
  `python box/pretest.py --name c3_oblend --val box/work/c3/oproj_blend_va.npy --weights 0.05,0.1,0.3,0.5,1`.
  Members to pass: every combo9 member (box2's `box2_kept_combo9.json` paths; va columns in pool order via
  `box2_combo_va.py`'s alignment), box4_j26c_va, box6_j18k24g6x / k20g6x, J13's rgx-K24 bag, B15's config-pair file, and
  S1's file when it exists. **PASS:** share-1 delta >= +0.0003 (4/4). **Build:** second weight vector in `box2_combo.py`
  (values from the refit blend, order from the within blend) + the L33 bag over halves.
- **Leak status:** val family scores and val labels only; weights cross-fit on the house halves.

### S3. The cohort columns (rare items, light users) through the order-only read-out: the laptop decides in 3 minutes
- **Mechanism.** Same identity, applied to the arms cycle 2b already has in `mg_c2_pretest.py` (K, Kk, NB, NB+cc, cc+N, N):
  p_final = combo8's values re-ranked by z1 = B0 + GBDT residual. Their within-all gains (+0.0003..+0.0005) and in-cohort
  gains (rare +0.004..+0.006) are measured; the global read-out so far used value-changing transforms only.
- **Expected:** +0.00005..+0.00025 (within-all x 0.3..0.7); P(>= +0.00010, 4/4) ~0.3. Not structural on its own (the
  cohort gains convert only through clicked rare/light events, ~20% of pairs) but it is the cheapest confirmation that the
  order-only identity pays on this data, which S1/S2 then scale; and it is an extra within source for S2.
- **Laptop pre-test (`tools/loop/mg_c2_pretest.py`, BASE=combo8, < 3 min on top of a 2b run).** After `proj` add
  ```
  def oproj(z1, pb=None):                      # order-only: base values, residual order
      Pb = (p0 if pb is None else pb).reshape(-1, 10); Zr = np.asarray(z1).reshape(-1, 10)
      srt = -np.sort(-Pb, axis=1); rk = np.argsort(np.argsort(-Zr, axis=1), axis=1)
      return np.take_along_axis(srt, rk, axis=1).ravel()
  assert np.allclose(oproj(B0), p0)
  def osoft(z1, lam): return oproj(B0 + lam * (z1 - B0))
  ```
  and for every arm / round count `rep(f"R{r_} {k_} oproj", oproj(O[r_]))`, `osoft` at lam 0.5 and 2, the clicked-row
  promotion/demotion counts (all / light / rare) with within-all per fold, and the guard arm (where the two orders disagree,
  flatten the event's profile toward its mean by tau x (1 - within Spearman(B0, z1)), tau 0.25 / 0.5). Also the order-only
  version of the two segment mixes (`oproj(l_)` for the repeat / off-top w=1 logits). **PASS:** >= +0.00010 (4/4) with
  within-all positive 4/4 and promotions > demotions. On PASS the same columns at eval are the 2b build; on FAIL with
  promotions > demotions but a flat global, the base's value profile is the binding constraint (report the guard arm).

### S4 (engine choice inside S1/S3, not a separate claim). Conditional-logit residual vs binary residual on the laptop
- Same `oproj` read-out, the residual GBDT trained with the 10-way softmax objective on clicked train-fold events with
  init_score = log q0 (combo8's shares), lr 0.03, 7 leaves, min_data 500, 300/600 rounds; arms K, Kk, NB, NB+cc. It tells
  whether the binary residual wastes its capacity on between-event moves the read-out discards (B17 is not this: it
  replaced the binary loss inside a family and kept the outside option). **PASS:** CL oproj >= binary oproj + 0.00005 (4/4)
  -> S1 runs with OBJ=cl (as specified); otherwise S1 can run as a binary head on clicked events only (OBJ=binary, hc rows).

## 2. Diagnostics to print in the same runs
- Per within source: within-all AUC of its order; AUC(oproj(z_f)) - AUC(base) (the within-swap table); has-click AUC of its
  own event sums and AUC(S_f x q_base) (the between-swap control: expected <= 0 for every member, B2/F4).
- Per arm: within-all delta per fold; promotions / demotions of the clicked row (all / light / rare); mean |rank move|.
- combo9 vs box4_j26a vs the pool: share of events where the within orders differ at rank 1.

## 3. `box/mg_c3_oproj.py` (box1, ~120 lines; spec, so box1 can write it without the laptop)
Inputs: `--base` (val file in pool `va_rowidx` order), `--members name=va[:Rva]` (Rva = train-row ids, aligned as
box/pretest.py does), `--fit none|cl|caruana`, `--out`. Steps: (1) load `adx/pool_rg/pool_r6_rg.npz` y / va_rowidx, `r_ev`
from data/train.npz, assert 10 contiguous rows per event; (2) base values p0 = isotonic or the harness's logistic
calibration of probit(rank(base)) cross-fit on the house halves (values only; the order-only read-out does not depend on the
calibration's shape beyond monotonicity, so `p0 = rank/n` is an acceptable first pass); (3) per member: z_f = probit rank,
c_f = z_f - event mean; print within-all AUC, AUC(oproj(z_f)) - AUC(p0), has-click AUC of logsumexp per event; (4) `--fit cl`:
on each house train half, conditional logit over clicked events with features [c_base, c_f...] (scipy L-BFGS, 10-way softmax,
L2 1e-3), order = X w on the test half; `--fit caruana`: 24 steps maximising AUC(oproj(sum)) on the train half; (5) write
`oproj_<name>_va.npy` for each single member and `oproj_blend_va.npy` (pool order), print promotions / demotions; (6) hand
every file to `box/pretest.py --weights 0.05,0.1,0.3,0.5,1`. Eval side: the same function on combo9's eval blend with the
members' ev files (pool `ev_rowid` order) gives the candidate CSV after rank-normalisation inside (0,1).

## 4. Not proposed, with the reason
- Any between-event work (section 0). An S_e x within-sharpness calibrator interaction: bounded by D2a (<= +0.00003).
- Eval-volume weight drift (item-vector heads gain +0.009 within per doubling of item clicks; eval has 1.75x day-4's): real,
  but needs every member at VAL_DAY=6 (not in 44 h); B18 covers the round multiplier; the rank blend self-adjusts partly.
  The label-free per-family eval/val within-spread ratio from the pool `ev_*` files is a 1-minute read if wanted.
- Self-training / distillation with per-event-normalised soft targets (r14 +0.00012 on a light model): teacher information,
  teachers have no train-row scores.
- Per-user within temperature (beta_u heterogeneity): real, measured, does not convert (RESEARCH_LOG; D2c).
- New cohort columns of any kind: cycle 2b has their within gains; S3 is the right read-out, not a new build. Group profiles,
  clicker centroids, kappa, 2-hop, popularity and skip profiles stay closed (CYCLE2, J28/J29, 2b).
- Sum-preserving projection, log-share mixes, segment-gated level mixes: measured null in 2b (`proj`, `mix` arms).

## 5. Order (for the 06:45 target)
Now, in parallel: S3 on the laptop (3 min; proves or kills the identity on real columns); S1's CL head on box2/osprey's J18
worktree (40 min); box1 writes `mg_c3_oproj.py` and runs the within-swap table + S2 without S1 on the combo9 members and the
strong singles (20 min). Decision at ~03:45 UTC: if S3 shows promotions > demotions with a positive global 4/4, S1/S2 are
the build; S2 with S1 inside is the only path to +0.0007. If S3 is flat with promotions > demotions, the base's value
profile is the constraint and the guard arm's tau sets how much of the within gain is bankable. Nothing else in this cycle
is worth the remaining hours.
