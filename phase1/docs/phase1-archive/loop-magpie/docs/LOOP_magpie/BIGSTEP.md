# BIG-STEP hunt (magpie discoverer, 2 Nov 2026 ~13:00): is there ONE change worth +0.003..+0.005?

Board at writing: Learn2RecSmartly #17 at 0.831780 (`box_r7joint_refit.csv`), #15 at 0.832073 (gap 0.0003), #1 Latent
Space 0.834673 (+0.0046 in one day, 0.830118 -> 0.834673 on 2 Nov). Final ranking = private 70%. Everything below is
read-only reading of the repo, the loop docs on `origin/main`, `origin/claude-dev`, `origin/adarsh-p-p-pushed-that`,
`origin/loop-feinmaster`, `origin/loop-wasabi`, and the Fable round 2/3/4 notes; no compute was run here.

**Verdict in three sentences.** Every one of Luka's six areas has been measured on this data, most of them twice, and
every measurement says the same thing: the stack is at the information limit of the generator as the twin describes it
(real = twin segment by segment, T7; the twin's own pipeline leaves 0.09 of global AUC to pure estimation variance that
no re-fit, re-weight or recalibration recovers). A +0.0046 one-day jump is the size of ONE known component that a
0.830 team can still lack (history clicks in the item fit = one doubling of item clicks = +0.009 within = +0.0045
global; or exposure channel +0.0014 board + second lineage +0.0015 + listwise head +0.001), or a shared/blended file;
we have all of those. The two places that are NOT measured are listed below (B1, B2) with pre-tests that decide them
in < 30 min each; honest expectation for both is +0.0003..+0.0015, not +0.003.

---

## 0. Already tried (by Luka's six areas; id -> where the number lives)

Notation: R5 = `docs/R5_LOOP/RESULTS.md` (adarsh branch), FM = `docs/LOOP_feinmaster/RESULTS.md`, W = wasabi,
F2/F3/F4 = `research_notes/2026-11-0x_fable_round{2,3,4}.md` (claude-dev), BOX = `box/RESULTS.md` (claude-dev),
RL = `docs/RESEARCH_LOG.md`, 5B = `docs/RESEARCH_ROUND5B.md` (twin tests T1-T28).

### Area 1: data and label construction (which events/targets train the model)
- `pipeline.train_events`: TARGETS=first = each user's FIRST event in [c, split end) (6-day window at c = day 1 in final
  mode: delays to 144 h, eval-like); TARGETS=all adds every event in [c, c + 24 h). Final mode: cutoffs days 1-6.
- First-event-only training -0.00029; eval-mix importance weights -0.00040; non-first x0.5 +0.00002 (R5 round 8/14).
- TARGETS=all window to the split end (Q30/W5): -0.00025 (4/4 < 0), house gate FAIL. TARGETS=all "history mismatch"
  (own history has post-cutoff clicks): dead (W fresh-eyes).
- Targets >= 48 h after cutoff (BOX C k24c_d48 0.81178) and eval-delay-matched row weights (k24c_evw): +0.00000.
- Latest cutoff only -0.00034; latest x3 +0.00000; drop latest -0.00007 (R5 r14). 6-h cutoffs: dead (RL §3).
- Eval-matched cohort weights for the greedy (Q10) +0.00003; per-cohort blend weights -0.00002..-0.00004 (F2 1d, Q48).
- Self-training on target rows (label-free) +0.00012 single model, absorbed (R5 r14).
- Objective: binary logloss beats xendcg listwise (-0.00093) and lambdarank (+0.00004); learned L2 stackers <= rank
  average (L24 net +0.00004; Q29 -0.00004).

### Area 2: eval construction (first event at/after cutoff, its timestamp, the gap to the last history click)
- Metric is one ROC AUC over a random ROW subset (public 30% / private 70%), not per event (R5 r12).
- Delay (hrs_since_cut): has-click flat in delay 0.620-0.638, blend P(any) tracks it; delay > 72 h scaling best
  +0.00003 (Q43); delay x exposure <= +0.00001 (Q40); eval delay shift as val->eval mismatch dead (FM F14); within-AUC
  fall with delay is light-user selection (flat at h_len 20).
- Gap since the user's previous event / last history click (T8, F15 session/activity): has-click 0.622 -> 0.632 over
  the whole range, twin flat; F7 activity/selection channel dead; F15 new-user history timing dead.
- Warm-up click density / train event rate as c_u evidence: event has-click AUC 0.561 alone, residual +0.00002 (R5 r14
  `r14_warmrate.py`).
- Format/side channels: row position, id ranks, minute-of-hour, file order all uniform/label-free (F3 1d, W audit);
  527,985 distinct submission values (no tie loss); 0 cold items in eval; eval histories all < C7.
- Features already in every GBDT: hrs_since_cut, h_since_last_h, h_span_h, h_n_1d, u_since_last_imp_h, u_imp/u_clk per
  day (RATES), h_len, in_hist_*, time bucket dropped (no signal, NOCAL).

### Area 3: warm-up history (clicks before 20 Jan)
- `build_click_log` merges train histories, EVAL histories and train labels, deduplicated by (user, item, minute);
  every taste estimator reads the full log < c (not the 20-click window), so warm-up clicks of eval-only users are in
  the final fit. 58% of all known positives are history clicks; real warm-up clicks are as informative as logged ones
  (T9). Weighting: sphfit WARM_W 0.5, FT_LOGW 0.3 (production) / 0.6 (kept k20r5lw6g, +0.00008); weight 1 with
  pseudo-slates +0.00003 (Q36); k^0.5 duplicate weighting +0.0003 within on the production scorer (W6).
- History items as EXPOSURE evidence for cold users: +0.00020 net (FM F1/A1, the feinmaster loop result); in the
  l15_l14 head (L28) +0.00005 vs pool + kept.
- Recency inside the history: hour-decay dead at every lag (Q8); newest-10 vs oldest-10 of 20 clicks 0.8063 vs 0.8030
  on 11.7k users = inside noise (F3 1c).

### Area 4: the 37% no-click events / between-event ranking (feinmaster's area)
- Pair accounting (F3 1a, FM F4): same-event pairs are 0.002% of all pos/neg pairs; positives vs rows of no-click
  events 39.6% (AUC 0.8115), vs skips of other clicked events 60.4% (0.8214). Share-only (P(any) constant) costs
  -0.0058; P(any)-only 0.569. Blend calibrated: sum p per event = 0.629 = has-click rate; log q + lambda log S_e has
  its optimum at lambda = 1.0 (0.6/0.8/1.2/1.5 all lower); within/between scale g = 1.0 optimal (FM F4).
- Twin ceiling (5B §0): TRUE P(any) x our share = +0.008 global; our P(any) x true share = +0.090. The whole has-click
  channel is worth +0.008 even when perfect.
- Has-click AUC of the pool 0.674 BEATS the static-c_u posterior ceiling in every evidence cohort (0.604/0.657/0.678/
  0.703/0.702/0.732 vs 0.500/0.571/0.603/0.624/0.642/0.654): most of the has-click skill is slate attractiveness, which
  is the same estimation problem as the shares (F3 1b). c_u static, no drift (Q39), no lag-1 state beyond c_u.
- Dedicated event-level P(any) models: LightGBM on per-event stats 0.6697 vs GBDT-implied 0.6702 (T6); event GBDT /
  isotonic / 2-parameter / row calibrators as recalibration -0.00022..-0.00208 (Q41); event P(any) residuals from the
  MNL nets' sum p, rglgb, LSE, family disagreement -0.00000 (FM F4); two-component greedy -0.00401.
- Cohort work (FM F2 stake table -> F3/F5/F7/F8/F13-F20): new user ceiling +0.0023 val (x0.46 on eval), h 1-4 +0.0056,
  delay48 +0.0017 (x2 on eval); everything built was <= +0.00002 except A1 (+0.00020). Nested/non-MNL no-click (H8/T1):
  residual z 2.2 at most, closed; IIA confirmed (Q25).
- **Did feinmaster miss something big?** No. They covered recombination, cohort scaling, activity/selection, delay,
  event-level exposure geometry and cold-user evidence. The only c_u evidence outside the user's own record (warm-up
  click density) was dead at +0.00002 (R5 r14) and the generator gives c_u no observable correlates (T8, Q43, F7).

### Area 5: generator structure
- 8-dim unit-sphere taste for users and items (kurtosis test; D = 8 peaks; extra dims hurt, T12); users uniform on S^7
  (T10, no shrinkage target); beta ~4.7 (twin 5.75); repeat bonus (LOO gamma ~0.5, GBDT features absorb it);
  c_u ~ N(2.8, 0.6^2) static; no drift; no sequence structure (SASRec 0.53); no position bias; no calendar effect.
- Sampler: ~19-dim latent exposure space independent of taste (T11/T13/T19, R^2 of taste on exposure -0.14), discrete
  ~20-group mixture pi_u (twin v3, k-means 0.887 right); exposure typicality enters UTILITY (hinge, share-only, not
  has-click) = the +0.0017 family / +0.0067 head channel; twin item-side exposure ceiling +0.0019 global (Q22) = reached.
- Dead estimator routes: joint MLE 0.821, MCEM/marginal MLE (beta inflation), anchored refinement, logistic MF,
  residual ALS, IPW cells, c_u-weighted skips, EB priors from exposure (F4 1a/1c), Gibbs BPMF (L7), HPF (L12), pairwise
  (L8), click-only iALS (L3), 11-way MNL refinement (L2), free-embedding nets from random init (Q45, D, A1-A4 random).
- What survived: staged SVD -> within-slate softmax FT -> sphere-8 (+ sphfit MAP on the sphere +0.0016 within) and the
  signed observed-only ALS basin (L1/L14) as the one decorrelated factor estimator; both are in the kept set.
- Item ceiling: perfect users lift items +0.011 cos (T3) and +0.004 global needs about that whole +0.01 cos (T4). User
  side at Bayes limit (T2 exact IS posterior +0.000 within). Split-half item reproducibility real 0.537 < twin 0.602:
  real clicks are noisier than the twin, not richer.

### Area 6: global-AUC mechanics
- Rank vs probit-z blend +0.00001; 144 Caruana steps +0.00000 (Q46); full-val Caruana refit over fixed weights
  +0.00021 held-out, carried +0.00049 on the board (J8); L31/L33 bake-off and risk audit queued.
- Cross-event order of the blend is at a local optimum (lambda scan, Q41, F4); per-segment weights dead (Q48).
- Board noise: SE of a file-vs-file step ~0.00012 public, carry ~1:1 (Q42, L19); winner's curse of picking the best of
  k uploads +0.00006..+0.00017.

### Lineage/blend side (for completeness; not Luka's six)
L1 basin exhausted (L17 zero headroom; L2/L3/L6/L8/L9/L11/L12/L13/L20/L21/L23/L24/L25/L29 dead); public pipelines ATU,
AA, Riaz, H1di <= +0.0001 or dead (J6, Q47); only rglgb/rgxe/rggen (Russ-YANG rebuild) and l15_l14xm were worth > +0.0003.

---

## 1. What a +0.0046 one-day jump means (arithmetic, not speculation)

| Known component a 0.830 team can still lack | Measured size for us | Source |
|---|---|---|
| History (warm-up) clicks in the item fit = one doubling of item clicks | +0.009 within = ~+0.0045 global | F3 1c slope; Russ-YANG log warm 0->1 +0.009 standalone |
| Exposure/sampler channel in the GBDT | +0.0014 board (31 Oct) | R5 Q11/T25 |
| One decorrelated lineage at near parity (rho 0.906) | +0.0015 board (1 Nov) | R5 H1 |
| 11-way choice head / event aggregates | +0.001 | Russ-YANG log, our MNL nets |
| Sphere-8 projection of fine-tuned vectors | +0.0033 board (v9 -> v10, old stack) | README |
| Rank-blend with another team's public file at rho 0.90-0.96 | +0.0015..+0.002 | round 1 H2 pricing |

Any one of the first or last rows, or two of the middle rows, is the jump. Nothing in the data supports a seventh
component: F3 Q2 searched for one and found none; the twin leaves 0.09 global of pure estimation variance (5B §0) and
real = twin at every segment (T7). The ten-team cluster at 0.8324-0.8333 is inside the "correct estimator at eval
volume" band (F3 Q1 estimate 0.835); one team at 0.8347 is +1.7 public SE above that cluster, which the public noise of
a single team's file (~0.001) plus max-of-70 easily produces. Do not chase it with a structural bet in the last 36 h.

---

## 2. Ranked hypotheses with pre-tests (ranked by expected value; none is plausible at +0.003)

Common inputs on the box: `data/train.npz` (r_ev, r_user, r_item, r_ts, r_click, e_user, e_ts, h_*), `data/eval.npz`,
pool export `box_pool.npz` (va_<family>, y_va, va_rowidx -> train row index; 479,090 rows, 47,909 VAL_DAY=4 first
events), kept val files `*_va.npy` in pool order, refit weights from `box/refit_write.py`. Constants: T0 = 1737331200,
C4 = 1737676800, C7 = 1737936000, DAY = 86400.

### B1 (rank 1, area 1): train/serve quality alignment of the taste features — OOF full-window item vectors for the training frames
- **Mechanism.** Every training frame at cutoff c uses item vectors fitted on clicks < c (62k at day 1 ... 370k at
  day 6); the eval frame uses vectors fitted on 432k clicks + all histories. The GBDT therefore learns how much to trust
  `sph_*`/`post*` columns at a LOWER signal-to-noise than it meets at eval, and leans on popularity/exposure/repeat
  accordingly; item-count columns (i_clk, i_imp) encode the item's own reliability but not the global fit quality, and
  trees cannot extrapolate past the largest training frame. The alignment: fit the item vectors ONCE on all clicks
  before the split end (val: < C4; final: < C7 incl. eval histories), out-of-fold by EVENT (5 folds), and give each
  training row the vectors of the fold that excludes its own event. User-side features stay as-of-c (history/skips
  before c), exactly as at eval. Also sharper training features = cleaner trees.
- **Why the stack misses it.** Every family (ours, Adarsh's, rglgb, the l15 heads) builds frames with as-of-c item
  vectors; the two population tests that touched frame quality (latest cutoff x3 +0.00000, drop latest -0.00007) change
  sample size, not vector quality. Never measured.
- **Evidence against (be honest).** Re-weighting toward late frames did nothing (R5 r14), and the val -> board offset
  (+0.0134) is at least as large as the volume slopes predict, so there is no sign the trees under-trust taste at eval.
  P(>= +0.001 val) ~0.2; P(>= +0.0005) ~0.4; expected +0.0003..+0.0015.
- **Pre-test (< 30 min box compute after ~1.5 h of coding).** VAL_DAY=4, single light production model, no bag, no
  exposure, no SPHFIT (so the only difference is the item vectors): flags
  `VAL_DAY=4 K_SVD=14 FT=1 SPH=1 KAPPA=1 POST=1 POST_ITEM=1 POST_FIT=1 PSKIP=1 UCU=1 RATES=1 NOCAL=1 OE=1 EV=1 BAG=0`.
  Control: as is (ft files `ft_c{day1,2,3}_k14_r0.4_c0.35_e8.npz`, already cached). Arm: 5 files
  `mg_oof{f}_c1737676800_k14_...npz` = `build_ft.py 4` with the click-log and slate examples of event fold f removed
  (fold = `r_ev % 5` over all train events < C4; the SVD init also excludes fold f's clicks), then a hook
  `FT_OOF=mg_oof` in `pipeline.build` that splits `evs` by fold and calls the feature code per fold with that fold's
  V (sphere projection, Rocchio, posterior all recomputed from that V; the val frame at c = C4 uses the ordinary all-
  data `ft_c1737676800` file, unchanged). Report global AUC on the 47,909 val events, within-event AUC, and the
  paired event-bootstrap SE (200 draws). **PASS: arm - control >= +0.0005 (SE ~0.0002) -> build; >= +0.0015 -> CANDIDATE
  BOMB; <= +0.0002 -> DEAD.** Add the free sanity row: control vs a control whose VAL frame uses day-3 vectors
  (`ft_c1737590400`), to see how steep the head's own quality response is.
- **Build sketch if PASS.** Final mode: 5 OOF fits at C7 on train labels + train/eval histories (fold by event over
  the 686,824 train events), frames c = day 1..6 with per-fold vectors, eval frame with the all-data C7 vectors; the
  same for sphfit (`lsphfit.py` per fold) when SPHFIT is on; then the box/family.py exposure recipe on this cache as a
  NEW family (`oofx24g`) gated vs pool + kept with a same-recipe control. Cost: 5 FT + 5 sphfit fits instead of 6 + 6.
- **Leak note (flag).** Training rows would use labels AFTER their own cutoff but before the split end (other events,
  other users and the same user's later events; never the row's own event, never any val/eval label). This crosses the
  team's self-imposed "labels strictly before each row's cutoff" rule FOR TRAINING ROWS ONLY; it is competition-legal
  (train labels only) and the val measurement stays honest (val labels never enter any fit). Needs Luka's explicit OK
  before a final is built. Residual asymmetry: a training user's LATER re-click of a slate item pulls that item toward
  the user (eval rows have no future); re-shown items are 2.6% of rows, re-clicked later far fewer. If the arm passes,
  run a user-fold OOF arm (users hashed into 5 folds; a fold's fit excludes all its users' events): if user-fold ~
  event-fold the asymmetry is negligible; if user-fold is much lower, the gain was the repeat asymmetry -> DEAD.

### B2 (rank 2, areas 4 + 6): between-event audit of the CURRENT stack (box_r7joint_refit), with a stop rule
- **Why.** All between-event numbers above were measured on r6_rg (0.81747) or earlier; the shipped file is the refit
  blend (val 0.8183) with l15_l14xm (w 10) and rgxe (w 8) carrying the most weight. The refit changes cross-event
  levels (Caruana weights fit on global AUC), so lambda = 1 and the cohort calibration should be re-checked once.
- **Pre-test (10 min, val files only).** Rebuild s = refit blend on the 479,090 pool rows (`box/refit_write.py`
  weights). (a) global AUC (expect 0.8183 in-sample), within-event AUC. (b) 2-fold-by-event cross-fitted isotonic
  p(s); S_e = sum p per event; has-click event AUC of S_e (pool was 0.6737); share q = p / S_e. (c) lambda scan: AUC of
  log q + lambda log S_e for lambda in {0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5}, lambda chosen on one event half, scored on
  the other. (d) cohort calibration table: mean S_e vs realised has-click rate for u_imp = 0 / h_len = 0 / h 1-4 /
  delay >= 48 h / u_imp >= 300 / events with 0, 1, 2+ in-history candidates / rows scored by a fold-in path (L1/L14
  new users; rgxe's 70 mean-filled rows): report |delta| in rate units and event counts. (e) pair-type decomposition
  (pos vs no-click-event rows, pos vs clicked-event skips) for this blend. **PASS (something to build): cross-fit
  lambda* gain >= +0.0003, OR a cohort with >= 2% of events and |mean S_e - rate| >= 0.03 (a cohort offset then
  recovers ~+0.0003), OR has-click AUC of S_e < 0.670 (the refit lost between-event skill).** Expected: lambda* = 1.0
  +- 0.1, |delta| < 0.015 everywhere, S_e AUC 0.675-0.680 -> between-event CONFIRMED at optimum; write the number next
  to the file and stop looking here. Upper bound for any between-event work remains the twin's +0.008 at PERFECT P(any),
  of which the data-limited c_u part is unreachable (F3 1b).
- **Leak note.** Val labels only, cross-fit by event; nothing written to kept.json or a CSV.

### B3 (rank 3, area 3 + 5, small): no-click slates as negatives in the production fine-tune, as a BACKBONE SWAP in one family
- **Mechanism.** `softmax_ft.finetune` uses clicked events only; 37% of events (2.5 M skip rows before C4) never touch
  the item vectors. The box's A1 `oo` arm (outside option, all events) scored within 0.7917 vs 0.7907 reference at
  rho 0.972: +0.0010 within standalone, i.e. ~8% more effective click data. It was gated only as a DECORRELATED lineage
  (fails the rho bar) and never as a replacement of the vectors inside one production family (F3 Q3 idea 4, P 0.3).
- **Pre-test (one family, ~1 h box).** `box/drivers/fam.sh` K24 lineage with the `oo` fine-tune in place of
  `get_ft` (same SVD init, same epochs, learned c0 as in `box/embtest.py`), then box/family.py exposure recipe,
  `box/gate.py` vs pool + kept with the same-recipe control (a plain K24 rebuild gates at +0.00006 = the noise floor).
  **PASS: house delta >= +0.00015 (4/4) net of the control.** Expected +0.0000..+0.0004.
- **Leak note.** Clean (impressions and labels < c, own slate).

### B4 (rank 4, area 5, small, unowned Q7): heteroscedastic users in the item fit
- **Mechanism.** Per-user choice sharpness beta_u has a REAL split-half signal (+0.10 vs +0.007 null, RL §9) but was
  only ever used as a scoring feature (+0.00002). As a WEIGHT in the item fit (each user's softmax examples weighted by
  clip(beta_u / mean, 0.5, 2), beta_u from the user's pre-cutoff events) it is weighted-least-squares efficiency:
  gain ~ CV(beta_u)^2 of effective click data. Q7 in Adarsh's queue is OPEN and not in LOOP_CLAIMS' owned list; confirm
  with Adarsh before posting.
- **Pre-test (10 min).** `splithalf.py` at the day-4 cutoff, K14: c_AB of the deployed estimator with vs without the
  beta_u weights. **PASS: c_AB +0.010 (the team's established bar), then within AUC on the 30,157 clicked day-4 first
  events >= +0.002 before any family is built.** Expected +0.002..+0.005 c_AB (fail); P(pass) 0.2.
- **Leak note.** beta_u from events < c only.

### Not proposed (closed by the lists above, do not re-open)
Any P(any)/c_u model or recalibration; cohort specialists; delay handling; TARGETS/window/weighting changes; warm-up
weight grids; recency/decay; item appeal trends; eval-slate taste evidence; IPW/EB/logistic/BPMF/HPF factor
estimators; L1-basin siblings; another public pipeline; per-segment or learned stackers; tie-breaking; K/seed grids.

## 3. Recommendation
Run B2 now (10 min, decides area 4/6 for the shipped file), code B1 and run its pre-test (the only unmeasured
construction lever; needs Luka's OK on the training-row leak line before any final), B3/B4 only if the box is idle. If
B1 and B2 both fail, the remaining 36 h belong to variance reduction and the honest pick (J10, J11, L31/L33), not to a
new mechanism: the data says there is no seventh component.

---

# Round 2 (2 Nov ~15:00): not a missing mechanism; procedure, scale and selection

Board: #18 at 0.831780, 15th 0.832491 (gap +0.00071), Latent Space 0.834673. Since round 1: B1 DEAD (OOF cleaner
training-frame vectors -0.00021 / -0.00029; day-3 vectors in the val frame -0.00347: the head needs training rows whose
feature noise matches eval's), B2 STOP (shipped blend at the between-event optimum: lambda* 1.0 on 8/8 halves, S_e AUC
0.6732, no cohort |delta| >= 0.03), L7 closed. box4 batch 1 negative (no off-log clicks, no item-CTR drift, has-click
flat in delay/gap, no contextual taste); box4 now on slate-context/IIA + re-click, box3 just started: nothing below
touches those. Still read-only; no compute here.

## 0. Luka's five "other ways to gain +0.003 in a day", each against what is already measured

| | Route | What the repo says | Leak rule |
|---|---|---|---|
| (a) | A much stronger single model: large neural slate / transformer over full histories on all events | dnet (raw IDs, 11-way, all events) 0.540 while train loss falls: memorises; SASRec 0.53; random-init fine-tunes never learn (0.54-0.59), every SGD net stays in its SVD init's basin (rho 0.97); taste is 8-D and static, so a sequence model has nothing to learn beyond the sphere; another learner on the same frame rho 0.978; MNL slate nets with the exposure branch ARE in the pool (mnlx_*, best single model 0.8146); learned L2 stackers <= rank average (L24 +0.00004) | clean, but dead |
| (a') | GBDT with far more frames / targets | 6-h cutoffs = daily (0.80983 vs 0.80993, PROBE_TRANSFORMER §18); latest frame x3 +0.00000; TARGETS=all window to the split end -0.00025 (W5); first-only -0.00029; the head is sample-saturated, the item vectors are not, and only new clicks feed them | clean, dead |
| (b) | A different validation / selection procedure; are strong families lost at the noise floor? | Keep bar raised to +0.00010 because a same-recipe re-seed passes at +0.00006; ~12 gate_log FAILs sit at +0.00001..+0.00005 with 3-4/4 folds; L10 joint over 27 magpie siblings = nothing, L18 drop-one = l15_l14xm + rggen carry everything, L24 joint stacker +0.00004; refit optimism +0.00014 at 47.9k val events (L33). **Never done: one nested joint over ALL ~65 gate_log candidates vs the full 8-kept base, and a second val day to cut the floor.** -> B5, B6 | clean |
| (c) | A different target: every event with eval-like features; pseudo-labels; transductive eval slates | TARGETS=all already trains every event in [c, c+24 h) with as-of-c features (eval's information state); window to the split end hurts (W5). Self-training on target rows +0.00012 light model (from the full model +0.00020 = distillation, not information), absorbed (R5 r14). **Transductive eval slates are already in production**: `r5b_expo.exposure_feats` puts every user's own first target slate into the exposure SVD (at eval = all 529,390 eval impressions, label-free) and into e_u; T16/T23 measured that step at +0.0002..+0.0004 and it is in every exposure family. Other users' eval slates beyond that carry no taste (R^2 taste-on-exposure -0.14, T14/T19; Russ-YANG matching AUC 0.508) | own slate + all first target slates = the team rule as written (BRIEF: impressions before the cutoff plus the scored slate); the item-side SVD over all eval slates is competition-legal and label-free; a user's LATER slates are the forbidden part and nobody uses them |
| (d) | Big ensembles of independently trained full stacks | Seed noise ~0 on real data as on the twin (Q34); rg 3-seed bag +0.00001, "already averaged out by the blend" (R7 R1); rgxe 1 -> 7 seeds +0.00003 in the refit; J10 3-fit L14 average + NSEED 12 head +0.00000 as replacement; same-recipe rebuild +0.00006 = the floor. ~18 families in the blend already average the seed noise. -> B7 (idle boxes only) | clean |
| (e) | Something mis-optimised in global AUC over 529k rows | Metric = one ROC AUC over a random row subset; rank vs probit +0.00002 (L31); Caruana 48/96/192 steps flat; between-event (lambda, cohort calibration, S_e) at optimum for the SHIPPED blend (B2); logloss beats every listwise objective; tie loss 0; winner's-curse pick rule written (L19/L30) | n/a |

What a +0.0046 day looks like is unchanged from §1: one of {history clicks in the item fit, exposure channel + second
lineage + choice head, sphere projection}, all of which we have, or a file blended with another team's (never ours).
The twin's pure estimation variance (0.09 global, 5B §0) and "real = twin segment by segment" (T7) leave no seventh
component; round 2 found none either.

## 1. New items, ranked by expected gain x probability (all small; honest numbers)

| rank | item | box | cost | expected | P(pass) | decides |
|---|---|---|---|---|---|---|
| 1 | **B5** joint nested re-admission of every gate_log candidate vs pool + 8 kept | box1 (val files) | 40-60 min | +0.00003..+0.00010 | 0.25 (>= +0.0001) | whether selection noise hides anything; gates B6 |
| 2 | **B3** (round 1, still OPEN) no-click slates in the fine-tune as a backbone swap in one K24 family | box1 (K24 caches) | ~1 h | +0.0000..+0.0004 | 0.3 | the only unmeasured estimator-side item (A1 `oo` +0.0010 within standalone) |
| 3 | **B6** pooled VAL_DAY 4 + 5 selection and weights | box2 + box4 | 6-8 h wall each | +0.00005..+0.00020 private | 0.4 given the B5 band | conditional on B5 landing in +0.00004..+0.00010 |
| 4 | **B7** whole-stack re-seed bag of the top-weight families | box2/box4 idle | 2-3 h per family | +0.00003..+0.00010 | 0.15 (>= +0.00015) | free pre-test on existing files first |

Pre-tests, pass bars, build specs and leak lines are in QUEUE.md B5-B7 (B3 unchanged). Boxes: box1 = B5 then B3 (both
need box1's val files / K24 caches), then J12-J14 as queued; box2/box4 = B6 only on a B5 band result, else B7 or
nothing. Nothing here overlaps box3/box4's bomb hunt (slate-context/IIA, re-click) or Adarsh's owned R-items.

## 2. Considered and NOT queued (so nobody re-opens them)
- Neural slate transformer / big net on raw IDs or full histories (a): dead on three measurements (dnet, SASRec, A-grid).
- More frames, half-day cutoffs, longer target windows, eval-mix weights (a', c): all measured <= 0.
- Pseudo-labelling eval rows for the head or the item fit (c): +0.00012 light-model, absorbed; EM-style soft outside
  option over all events IS B3's `oo`.
- Other users' eval slates in the exposure SVD (c): already in production (every user's first target slate), legal and
  inside the team rule; later slates of the same user: forbidden and unused.
- Learner swap (CatBoost/XGBoost/net on the production frame): rho 0.978, +0.0000 (R5, xgb_final.py).
- Twin-simulated data as pre-training: the twin knows nothing about the real item vectors; nothing to transfer.
- Per-day re-tuning of K / weights at eval volume alone (Q24-like): W3 shows no growth day 4 -> 6; B6 covers the
  honest version (pooled, paired).
- Anything between-event, c_u, P(any), delay, cohort, recency, repeat, format, tie-breaking: closed lists in §0-§2
  above and B2.

## 3. Recommendation
Run B5 now on box1 (it is the cheapest decisive test left and needs nothing built), B3 right after it; post B6 to
box2/box4 only if B5 lands in the +0.00004..+0.00010 band, B7 only to fill idle time. If B5 is DEAD, the honest
position is: the 8-kept bagged refit (box_r7joint_bag.csv) is our file, J12-J14 (cross-pollination with the rg frame)
are the last +0.0001..+0.0003 candidates, and the remaining hours go to the final-pick protocol (L30), not to a new
mechanism. The +0.00071 to 15th is 4-6 public SEs; nothing in this round promises it on its own.

---

# Round 3 (2 Nov ~17:45): the dead list is complete; four corners are left, none at +0.003

Board: `box2_r7joint_a2.csv` 0.832010 (team best; refit set + feinmaster A2 joint MAP column, +0.00023 against +0.00028
predicted), 15th 0.832491 (gap +0.00048 = ~4 public SEs), Latent Space 0.834673. Since round 2: B3 DEAD (+0.00004 net),
B5 running (JOB-magpie-30, box1), B6/B7 unposted. Read for this round (read-only): BIGSTEP rounds 1-2, RESULTS, QUEUE;
LOOP_CLAIMS, BOX_JOBS and the 2 Nov agent-exchange notes on main; box/RESULTS, box/QUEUE (J1-J21), box/MESSAGES,
box/BOX3 and every research_notes/2026-11-02_* file on claude-dev; Adarsh's R5 RESULTS headers; feinmaster's RESULTS
and QUEUE (F17-F20, FB1-FB3, A2/A3); SCOUT.md.

## 0. What is live now (do not duplicate)
- **G5/G6 group click share** (box3 batches 7-11): user's pre-cutoff click share of the candidate's exposure group.
  J20 `l15_l14hg` REPLACING l15_l14hxm PASS +0.00012 (4/4), final built; J21 (G6, multi-resolution + taste groups)
  +0.00002 over J20, not shipped; box3 is gating G6 inside the production family (~17:55); G7 (transpose) and G8
  (other user profiles) saturated; B20 dead (covered by G6).
- **J18 one all-blocks GBDT** (box2): val 0.81678, PASS +0.00010 (4/4) on top of pool + kept, does not replace the pool;
  final built; Russ-YANG block waits on permissions (J13 on box1: 0.8166 standalone, +0.00002 house, rerun NMAX 1500).
- J19 learner swaps DEAD; J17 more rg frames DEAD; J12 rgxl1 / J14 rgch DEAD; J15/J16 blocked (outside code).
- Next combined candidate (box2, Luka 17:40): a2 set + J18 + J20 + any G6 production family, refit + L33 bag.
- feinmaster: A2/A3 kept (the joint MAP column); FB1-FB3 (exact Bayes, c_u trait, drift, eps mixture, item radius) all
  dead; loop closed 16:05.

## 1. The round-3 angles, each against the record
| angle | what the record says | status |
|---|---|---|
| eval set used transductively: item show frequency across all eval slates (sampler item weights) | exposure SVD at eval already holds all 529,390 eval impressions (x_all, T21/T23); factor 0 dropped from ex_cos; GBDT i_imp/i_clk/i_ctr = train rows < cutoff (pipeline.py 147-150); Q44: all-target-slate count and +-12 h local count within 0.500, residual -0.00002; R14 f_i -0.00060; sampler static (box4 b1, box3 b4); SLATE_EVIDENCE: eval slates carry no taste | DEAD; rule-wise legal (label-free impressions) and already inside production |
| row order inside the event | clicked row position uniform 0.0993-0.1005 (R3 1d); within-minute rank AUC 0.5005 (box3 b6); wasabi audit | DEAD |
| click log as a sequence (time between clicks, sessions) | SASRec 0.53 / SignalRank 0.515; Q14 item2vec near miss; wasabi session carry-over dead; T8/F15 gaps; box4 b1 #3; h_since_last_h, h_span_h, h_n_1d, u_since_last_imp_h in production | DEAD |
| no-click utility as a function of slate quality | MNL outside option, IIA (Q25; T1 competitor coef real -0.175 vs twin -0.144, z ~2.4; box4 b2 crowding +0.0002 within); F17 slate statistics dead; FB2.1 c constant; FB2.2 exact user MAP = click mean; B2 STOP | DEAD |
| target encoding of (user, item-group) | = G5/G6 (J20 kept-replacing, J21 not better, G7/G8 saturated, B20 dead) | LIVE |
| what G5 implies | users differ in their response to what they are typically shown, beyond the global hinge and the continuous ex_cos; the nonparametric line is saturated at G6, the PARAMETRIC readings are untested: inside the exact likelihood (B9) and as a per-user slope (B11) | -> B9, B11 |

## 2. New items (QUEUE.md B8-B11), ranked by expected value x probability
| rank | item | box | cost | expected | P(pass) | why it is not on the dead list |
|---|---|---|---|---|---|---|
| 1 | **B9** full structural joint MAP: U, V free on S^7 + exposure hinge + repeat bonus in one exact 11-way MNL (A2's model, correctly specified) | box2/box3 | 1.5 h code, 25 min | +0.0000..+0.00015 | 0.25 | Q16/T20 fitted exposure with taste fixed; A2 fitted taste without exposure; box3 b3 used a fixed LS offset in L1 (+0.00057 within); FB3.2/3.3 extended A2 in other directions. Needs Nihal's OK (A2 is his; our own fitter) |
| 2 | **B8** attention-weighted skips in the signed-ALS item fit (skip weight lift^+a; V3 tested lift^-1 only and lost 0.0064) | box3/4/5 | 0.5 h code, 10 min | within +0.000..+0.003 (global +0.0001..+0.0003 on PASS) | 0.2 | V3 = inverse direction; V4 = c_u weights (sibling); b3 = mean offset not weight; P6 = repeat count only |
| 3 | **B10** eval-item-mix weighted gate, drop-one, nested Caruana and B5 re-admission (F16's 0.219/0.485/1.157/2.718 weights) | box1 | 1 h code, 30-60 min | +0.0000..+0.00015 private | 0.3 | Q10/R12 weighted by USER cohorts; F16 gated only a family mix over A1; the weighted refit and gate were never run; private = eval mix |
| 4 | **B11** per-user attention slope w_u on the continuous hinge, EB-shrunk, as head columns | box3/4 | 0.5 h code, 15 min | +0.0000..+0.0001 | 0.15 | beta_u was taste sharpness (+0.00002); F19 = popularity lean; G5/G8 = group profiles; the continuous per-user slope is unmeasured |

Pre-tests, pass bars, build sketches and leak lines are in QUEUE.md B8-B11. Leak status: B8, B10, B11 clean (labels and
impressions before each row's cutoff + own slate; B10's weights are label-free item counts); B9 as A2 (eval slates only
as impressions in ex_cos, exactly as production), inside the team rule as written. Nothing here is a rule question.

## 3. Honest expectation
Summed over all four, the expected gain is about +0.0002 held-out, of the same size as the a2 step. The round-3 angles
Luka listed are all measured null (section 1); the record now covers data/label construction, eval construction,
history, no-click events, generator structure, global-AUC mechanics, estimator families (squared / logistic / Poisson /
pairwise / Bayes / mixture / radius), exposure models (SVD / LDA / spectral / bilinear / group shares), selection
(nested, pooled days, re-seeds) and the public leads (SCOUT.md). Latent Space's +0.0046 remains best explained by a jump
to components we already hold (BIGSTEP §1). Recommendation: B9 and B8 first (both decide in under 30 min of box time
once coded; B9 is the one structural object left and sits on the lineage that produced today's only real gain), B10
alongside on box1 after B5 reports (it changes the pick rule for the private 70%, not the model), B11 only to close the
door. Keep the combined candidate (a2 + J18 + J20 + G6) and the L19/L30 pick protocol as the main line; none of B8-B11
is worth delaying an upload for.
