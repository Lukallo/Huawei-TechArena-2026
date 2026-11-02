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
