# Results

> **BOARD (2 Nov 06:04): `submission_r7_all.csv` scored 0.831326**, +0.000448 over r6_rg against +0.00042 held-out (1:1). It holds rgxe (our exposure inside the Russ-YANG LightGBM, +0.00031) and rggen (+0.00012).

> **BOARD (1 Nov evening): `submission_r6_rg.csv` scored 0.830878** (17th), +0.001452 over kl24, against +0.00139 held-out (1:1 again). **The H1 bomb landed.** 15th is access-1 at 0.831401 and 14th Epsilon at 0.831467: gap **+0.00052 to +0.00059**. Round 7 plan: rinse the H1 lineage (choice head, seeds, our exposure columns inside it, its features inside ours), hunt one more bomb, one executor building everything.

> **CANDIDATE CSV (1 Nov 21:18): `submission_r6_rg.csv`, current best (the H1 bomb).** kl24 pool + Russ-YANG LightGBM lineage (`rglgb`, rebuilt at the 27 Jan cutoff, 3 frame days). Held-out **+0.00139 over kl24** (4/4) and +0.00199 over 0.81538. Eval-side check: rglgb vs kl24 within-event Spearman 0.916 (val 0.906), so the eval mapping is right; 0 missing rows. New file vs kl24 Spearman 0.9954. Expected board about 0.8308. Format OK. Not uploaded.

> **CANDIDATE BOMB (1 Nov 16:45): Fable H1, the Russ-YANG LightGBM lineage rebuilt on our split (`rglgb`).** Standalone 0.81156; within-event Spearman with kw **0.906** (our families are ≥ 0.95). Paired held-out gate over the kl24 pool: **+0.00139**, folds [+0.00124, +0.00154, +0.00116, +0.0016], 4/4; greedy weight 16 (the largest). +0.00199 over 0.81538. At 1:1 carry, board about 0.8308 (top-15 line 0.830839). The final build is running: `logs_r6/rg_driver3.sh` → `submission_r6_rg.csv`. Our own rebuild of public code; no competitor files used.

> **BOARD (1 Nov 16:11): `submission_r6_kl24.csv` scored 0.829426**, +0.000127 over kw against +0.00013 held-out (exactly 1:1). Top-15 line 0.830839: gap **+0.00141**. Small family additions are now worth about +0.0001 each. The gap needs a structural jump.

> **CANDIDATE CSV (1 Nov 15:53): `submission_r6_kl24.csv`, current best.** kw pool + B6 K24 (Luka's sf lineage with exposure: `lsfx24g`, `mnlx_lsf_k24`). Held-out **+0.00060** over 0.81538, folds [+0.00060, +0.00067, +0.00058, +0.00056]; **+0.00013 over kw** (4/4). Expected board about 0.8294–0.8295. Format OK. Not uploaded.

> **BOARD (1 Nov 09:42): `submission_r6_kw.csv` scored 0.829299**, +0.000169 over r6_b, against about +0.00026 held-out (about 0.65× carry, within the ±0.00012 board noise). Top-15 line 0.830839: gap **+0.00154**.

> **CANDIDATE CSV (1 Nov 07:48): `submission_r6_kw.csv`, current best.** k pool + warm k12 exposure net. Held-out team **0.81585**: **+0.00048** over the 0.81538 baseline, folds [+0.00049, +0.00055, +0.00047, +0.00041]; +0.00006 over k (4/4); about **+0.00026 over r6_b** (board 0.829130), so the expected board is about 0.8294. Format OK. Not uploaded. Also written: `submission_r6_all.csv` (+0.00041) and `submission_r6_w.csv` (+0.00042), both below kw.

> **CANDIDATE CSV (1 Nov 05:57): `submission_r6_k.csv`, current best.** r6_b pool + A3 K20/K16 exposure lineages (tsfx20g, mnlx_tsf_k20, tsfx16g, mnlx_tsf_k16). Held-out team **0.81579**: **+0.00042** over the 0.81538 board-0.829024 baseline, folds [+0.00044, +0.00048, +0.00042, +0.00033]; **+0.00020 over r6_b** (4/4). Format OK. Expected board about 0.8293 at 1:1 carry-over (about 0.829130 + 0.00020). Not uploaded.

> **BOARD (1 Nov 00:36): `submission_r6_b.csv` scored 0.829130** (21st), +0.000106 against +0.00022 held-out, so about **0.48× carry-over** for these small warm-family additions (the exposure step on 31 Oct carried about 1.07×). Top-15 line 0.830839: gap **+0.00171**. Small blend additions are now worth about half their held-out value on the board, so the gap needs a structural jump, not more families.

> **CANDIDATE CSV (1 Nov 00:24): `submission_r6_b.csv`, current best.** w14 + B1 warm GBDT exposure bag (`tsfxw14g`). Held-out team 0.81560 vs 0.81538: **+0.00022**, folds [+0.00024, +0.00026, +0.00021, +0.00018], 4/4 positive. Format OK. Expected board about 0.8292–0.8293. Not uploaded.

> **CANDIDATE CSV (31 Oct 22:34): `submission_r6_w14.csv`.** Board file plus the warm k14 exposure net (`mnlx_warm_k14_seed0`). Held-out team 0.81555 vs 0.81538: **+0.00017**, folds [+0.00016, +0.00021, +0.00023, +0.00009]. Format OK (`logs_r6/fmtcheck.py`). Expected board about 0.8292. Not uploaded.

> **BOARD (31 Oct): `submission_r5b_team_greedy_k24.csv` scored 0.829024** (19th), +0.001391 over 0.827633. The
> held-out team blend predicted +0.00130, so validation carries over about 1:1 here. Top-15 line 0.830684
> (MUnemployed): gap **+0.00166**. Round 6 (Track A blender + Track B discovery) starts from this file: team
> held-out 0.81538, full-val 0.81542.

> **CANDIDATE BOMB (30 Oct): bilinear exposure term.** tsf20 + bilinear exposure scores **0.81407 vs 0.81308**
> (+0.00156 [+0.00131, +0.00189] vs its own residual baseline). Source: round-5b executor, `logs_r5b/bilin_stack.log`.
> The real sampler has about 10 user-specific exposure dims, independent of taste and hinge-shaped in logit; they
> act on within-slate shares, not on has-click (discoverer round 2). Next: Q11 puts a share-only exposure term into
> every production family (GBDT cache, MNL candidate logits, posterior), with full VAL_DAY=4 + final eval files, then
> the team greedy.

One entry per tested idea, newest last: queue id, script, standalone AUC, stack or global AUC vs the current best
validation, CI, verdict. Reference: the best single model is about 0.8131 on VAL_DAY=4 and the team blend 0.8141.

## Q0 (30 Oct): ACTOR-ALCHEMIST (AA) V31, reverse-engineered and blended. DONE, fallback path (step 3)

Scripts: `r5l_aa_seg.py` (eval segments), `r5l_aa_valcoh.py` (validation cohorts), `r5l_aa_theory.py` (blend-gain
model), `r5l_aa_blend.py` (files). Outputs are in `data/aa/`: `seg.txt`, `seg_extra.txt`, `valcoh.txt`, `theory.txt`,
`theory_w60.txt`, plus `aa_ev.npy`, `v30_ev.npy` and `head_ev.npy` (eval-row order) and `team_va.npy` / `team_ev.npy`.
Their repo is cloned at `data/aa/repo` (commit d090c4f, 30 Oct). Run it with `core.longpaths=true` on Windows.

**Step 2 (validation predictions for AA) isn't feasible.** V31 is `sigmoid(0.95·logit(V30) + 0.05·logit(MLP))`.
V30 is frozen in `ensemble.npz` as eval probabilities only. Rebuilding it needs the whole V1 to V30 chain, and their
own TRAINING.md says the package can't run on other inputs. The binaries (validation NPZs, features, weights for
other snapshots) weren't uploaded. Only the 5% MLP head could run, and only on the Jan27 snapshot representations,
which were fitted on clicks from Jan24 to 26, i.e. our validation labels. So it would leak. Q3 (rebuilding their
families) stays the honest route.

**Their local validation is our split.** AA's "Jan24" is the first event per user in [Jan24, Jan27): 47,928
events, the same count as our VAL_DAY=4 rows (`ovn_Rva`, 479,280 rows). Their new-user cohort has 2,860 events
and so does our `u_imp = 0`. Their "Jan26" is our day-6 split (35,138 events in both). So their audit numbers compare
directly with ours:

| VAL_DAY=4 cohort (their audit_24.json) | events | AA V31 | our tsf20 LGB | our team | team − AA |
|---|---|---|---|---|---|
| all | 47,909 | 0.8089 | 0.8130 | 0.8142 | +0.0053 |
| known user | 45,049 | 0.8127 | 0.8167 | 0.8178 | +0.0051 |
| new user | 2,860 | 0.7377 | 0.7465 | 0.7469 | +0.0092 |
| empty history | 552 | 0.5324 | 0.5650 | 0.5628 | +0.0305 |
| history 1–4 | 5,894 | 0.7407 | 0.7425 | 0.7449 | +0.0042 |
| history 5–19 | 23,694 | 0.8036 | 0.8079 | 0.8088 | +0.0053 |
| history 20 | 17,769 | 0.8356 | 0.8398 | 0.8410 | +0.0054 |
| delay 0–24 h | 35,022 | 0.8153 | 0.8196 | 0.8208 | +0.0055 |
| delay 24–48 h | 8,914 | 0.7926 | 0.7974 | 0.7986 | +0.0059 |
| delay 48 h+ | 3,973 | 0.7861 | 0.7868 | 0.7877 | **+0.0016** |

On the same recipe as ours (`pt2w`): day 4, ours 0.81068 vs AA 0.80890 (−0.0018); day 6, `pt2d6w` 0.83262 vs AA
0.83200 (−0.0006). Two caveats on Jan26: they early-stopped and selected all 31 versions on it, so 0.8320 is
optimistic, and Jan24 is their only untouched holdout. **Best estimate of AA's board score: about 0.8226 to 0.8250**
(Jan24 + our stable +0.0137 offset, or `pt2w`'s board-equivalent ≈ 0.8244 with the gap closing as data grows).
That is 0.003 to 0.005 below ours. Their README says "official score unknown", so there is no board anchor.

**Where they disagree on eval (`r5l_aa_seg.py`).**
- Spearman with our board file is 0.9661 (V30 alone 0.9661, the V31 head 0.9629, AA vs V30 0.99999).
- 89% of the rank-difference variance is *within* events. Within-event Spearman is 0.930 on average, and top-1
  agreement is 81%.
- Within-event agreement falls as the user's clicks get older. By hours since the last click it is 0.942 (< 6 h)
  and 0.892 (≥ 168 h). By delay since the cutoff it is 0.936 (0–12 h) and 0.905 (≥ 96 h).
- On repeat rows, AA ranks fresh repeats higher than we do: +0.011 for repeats < 24 h old, −0.0085 for ≥ 168 h
  (within-event rank-diff correlation with `in_hist_age_h` is −0.17).
- Between events (11% of the variance), AA ranks long-delay events lower (−0.016 at ≥ 96 h, ρ −0.12 with delay).
  It ranks h_len 1–4 users lower (−0.012) and new users higher (+0.011).
- AA is 0.968 with our models on popular items (pop q5) and 0.959 on unpopular ones (q1). Empty-history events
  agree least (ρ 0.80). AA's mean p is 0.0586 and our MNL's 0.0634. The event P(any) Spearman with our MNL is 0.949.
- **Reading:** AA's whole feature set uses an event-relative clock (exponential decays in hours on repeats,
  co-clicks and every history-similarity profile). Ours mostly uses position (last k) plus a few age features. AA's
  only near-parity validation cohort is delay ≥ 48 h, where the clock matters most. → Q8.

**Blend-gain model (`r5l_aa_theory.py`).**
- The model is binormal on probit-ranks with within-class correlation r. It was calibrated on 14 of our own
  validation pairs, comparing the actual rank-blend AUC over w against the model's bonus over linear interpolation.
  The ratio was 0.95 (per pair 0.82–0.99), so the model is accurate here.
  - Example: tsf20 + L_mnlsf_k24 (ρ 0.984) gave +0.00082 actual vs +0.00088 predicted.
  - Example: tsf20 + warm_k12 (ρ 0.969, −0.005) gave +0.00019 vs +0.00021.
- The eval Spearman with AA (0.966) maps to within-class r ≈ 0.965.

| AA board (assumed) | w = 0.15 | w = 0.30 | w = 0.50 | w = 0.60 | best w → AUC |
|---|---|---|---|---|---|
| 0.8226 (Jan24 + offset) | 0.82790 | 0.82781 | 0.82713 | 0.82654 | 0.19 → 0.82791 |
| 0.8245 (best estimate) | 0.82818 | 0.82837 | 0.82807 | 0.82768 | 0.31 → 0.82837 |
| 0.8276 (parity) | 0.82864 | 0.82930 | 0.82962 | 0.82953 | 0.50 → 0.82962 |
| 0.8290 | 0.82885 | 0.82972 | 0.83032 | 0.83037 | 0.58 → 0.83038 |
| 0.8310 | 0.82916 | 0.83033 | 0.83132 | 0.83158 | 0.71 → 0.83167 |

0.8305 needs AA's board score ≥ 0.8295 (+0.002 over ours), which contradicts their own untouched holdout. **Verdict:
the AA blend is worth about +0.0004 to +0.0007 on the board (w 0.15–0.30). It won't reach top 15 on its own.**

**Files** (rank blend `(1−w)·rank(ours) + w·rank(AA)`, re-ranked to (0, 1); row order and rowids identical to the
accepted `submission_team_greedy_tsn.csv`; 529,390 rows; no NaN; all strictly inside (0, 1)):

| file | Spearman vs AA | vs ours | expected board (AA at 0.8245 / parity) |
|---|---|---|---|
| `submission_r5_aa_w15.csv` | 0.97537 | 0.99924 | 0.8282 / 0.8286 |
| `submission_r5_aa_w30.csv` | 0.98326 | 0.99695 | 0.8284 / 0.8293 |
| `submission_r5_aa_w50.csv` | 0.99147 | 0.99148 | 0.8281 / 0.8296 |
| `submission_r5_aa_w60.csv` | 0.99456 | 0.98770 | 0.8277 / 0.8295 |

w = 0.65 was built and deleted: its Spearman with AA was 0.9958, above the 0.995 cap, so 0.60 is the top weight.
**Probe `w30` first.** It is the best or near-best file for any AA score in 0.8235–0.8276. Its board score also tells
us AA's level through the table: ≈ 0.8281 means AA ≈ 0.8235, ≈ 0.8293 means parity. Only if w30 scores ≥ 0.8292 is
`w50` worth a probe.

## Q11 (30 Oct, round-5b executor): exposure term in the production GBDT family. VAL PASSED; final + nets running

Scripts: `r5b_expo.py` (one leak-safe feature definition), `r5b_q11_family.py` (GBDT bag from the existing tsf K24
caches, no 6.6 GB rebuild), `r5b_expo_dump.py` + `r5b_slatenet_expo.py` (MNL net with a share-only exposure branch).
Logs: `logs_r5b/q11_val.log`, `logs_r5b/q11_final.log`.

**Leak check.** Exposure inputs are impressions only (the label is never read): every train row with event time
strictly before the row's cutoff (asserted per block), plus the target event's own 10 items. The item-factor SVD also
sees one target slate per user (the eval set gives exactly one per user). No user's later slates enter any feature.
At eval: all train rows (all before the 27 Jan cutoff) plus the eval slate.

**Features (38).** Item factors f = SVD k=24 of the normalised impression matrix; user profile e = mean f over base
impressions plus own slate. Products e·f over factor blocks 1–4, 5–8, 9–12, 13–16, 17–23 and 1–16 (value, event dmax,
event rank), cosine over 1–23 (+dmax), per-factor products 1–16, |e|, log n_imp. Factor 0 (popularity) is excluded.

**Full-stack result (no residual frame).** Same 2-config × 2-seed rank bag as `pipeline.fit_bag`, backbone
init_score = logit(postU_pclick), on `data/spec/pt2tsn24_*` (tsf K24 flags, training cutoffs days 1–3):

| Bag | VAL_DAY=4 AUC |
|---|---|
| control (same cache, same bag, no exposure) | 0.81279 |
| **+ exposure features (`data/pt2tsx24e_pva_bag.npy`)** | **0.81455** |
| difference, 200-draw event bootstrap | **+0.00175 [+0.00143, +0.00208]** |
| for reference: best existing family tsf_k20 bag | 0.81298 |

Every single model in the bag gains: 0.81259 → 0.81436, 0.81256 → 0.81434, 0.81271 → 0.81441, 0.81268 → 0.81445.
Top features by gain: `ex_cos` is the #1 feature of the whole model (above every taste feature), `ex1_17_dmax` #2.
The family is tsf **K24**, not K20: the tsf20 training cache was deleted, and rebuilding it needs 6.6 GB.

## Q10 (30 Oct): eval-matched cohort weights for the team greedy. DEAD

Script `r5l_q10_greedy.py`, log `logs_pt2/r5l_q10.log`. Pool: the 31 families of `submission_team_greedy_tsn.csv`
(team_greedy.py pool minus the later mnl_tsf_k16/k24 nets). Event weight = p_eval / p_val over the 20 cohorts
delay 0-12/12-24/24-48/48+ h × h_len 0/1-4/5-9/10-19/20 (eval 48-168 h mapped to val 48+). Weights run from 0.61 to
2.20; the delay-48+ cells get about 2× (eval has 16.8% there, validation 8.3%). Effective sample size 0.90.

| held-out fold | weighted AUC, old picks | new picks | Δ | unweighted Δ |
|---|---|---|---|---|
| 1 | 0.81390 | 0.81388 | −0.00001 | −0.00000 |
| 2 | 0.81578 | 0.81581 | +0.00003 | +0.00003 |
| 3 | 0.81404 | 0.81411 | +0.00007 | +0.00007 |
| 4 | — | — | — | — |

Fold 4 and the full-data refit (the pick-movement table and the eval file) didn't run: the harness killed the job
under system memory pressure (another heavy executor was running). The mean is +0.00003, and fold 1 is negative. That
is far below the pass bar (≥ +0.0002 on both folds), and the ceiling was only about +0.0005 anyway. **DEAD. No
`submission_r5_q10.csv` was built.** The greedy weights are insensitive to the delay/h_len mix: every family's
relative strength holds across cohorts.

## Q8 (30 Oct): event-clock (hour-decayed) history taste and repeats. DEAD at every gate

Script `r5l_q8_feats.py`. Logs: `logs_pt2/r5l_q8_stand.log` (standalone) and `logs_pt2/r5l_q8_resid.log`
(residual). Features: `data/r5l_q8_va.npz` (pt2tsf20_Rva order). Each pre-cutoff click is weighted by exp(−Δt/τ),
with Δt in hours to the target event, applied to:
- the ft taste (plain and Rocchio, with skips decayed the same way) and the sphfit 8-sphere Rocchio taste, for K14
  and K20 (tsf recipe vectors, w0.5s1t0 / `_prod`);
- the repeat sums (the candidate's own decayed past clicks over the full pre-cutoff log);
- the decayed evidence mass.

The τ = ∞ columns reproduce the cache's `ft_full`/`ft_roc`/`sph_roc` exactly (corr 1.0000).

**Standalone within-event AUC (clicked events), sph14 Rocchio:**

| τ (h) | all | delay 0-24 | 24-48 | 48+ |
|---|---|---|---|---|
| 24 | 0.7404 | 0.7486 | 0.7225 | 0.7090 |
| 72 | 0.7724 | 0.7815 | 0.7515 | 0.7395 |
| 168 | 0.7883 | 0.7967 | 0.7688 | 0.7586 |
| 336 | 0.7928 | | | 0.7661 |
| 720 | 0.7942 | | | 0.7669 |
| 1440 | 0.7943 | | | 0.7679 |
| ∞ | **0.7944** | 0.8025 | 0.7747 | 0.7672 |

ft14/ft20/sph20 behave the same way: monotone in τ, with ∞ best (within 0.0007) in every delay cohort, and the
largest loss from decay in delay 48+. Within repeat rows the decayed repeat sum is AUC 0.517 (τ 24) up to 0.556 (∞),
against 0.555 for `in_hist_cnt` and 0.516 for −`in_hist_age_h`. Recency carries no repeat signal either.

**Residual LightGBM on logit(pt2tsf20_pva_lgb)**: 2-fold by user, 150-draw paired user bootstrap. Base residual
0.81252.

| arm | cols | global Δ [95% CI] | d0-24 | d24-48 | d48+ |
|---|---|---|---|---|---|
| all decay features | 44 | −0.00007 [−0.00022, +0.00006] | −0.00001 | −0.00035 | −0.00009 [−0.00065, +0.00074] |
| finite τ only | 33 | −0.00000 [−0.00017, +0.00013] | −0.00004 | +0.00015 | −0.00003 |
| repeat sums + mass | 12 | +0.00004 [−0.00009, +0.00017] | +0.00006 | −0.00004 | +0.00003 |

The kill line is < +0.0002, so no GBDT family was rebuilt. Co-click profiles weren't rebuilt: `COCLICK=1` already
had day-decayed co-click sums (`cf_cos_d1/d7`) and gated at −0.0001 (`logs_pt2/gates.out`).

**The earlier "taste is static" test.** It decayed by **position**, not time: `pipeline.py` `DECAY` is a
per-position weight on the last-20 history (`svd_hq_*` only). PROBE_TRANSFORMER §2 (click-to-click similarity flat
over 60 clicks) is order-based too. Neither was split by delay. This test closes both gaps: decay by hours, on the
full pre-cutoff log, read by delay cohort, including 48+. Taste is static in time as well.

A structural reason it can't help long delays: every pre-cutoff click's age is (event − cutoff) + (cutoff − click). A
normalised exp-decayed taste is therefore *identical* for any delay, because the common factor cancels. Delay enters
only through the evidence mass and the unnormalised repeat sums, and the GBDT already has `hrs_since_cut` for those.
AA's narrow gap at 48 h+ isn't an event-clock advantage we can copy. More likely, our models simply lose more there
(AUC 0.786 vs 0.819), because long-delay users are a different population (more short histories: eval
delay-48+ is 33% h_len 1-4 vs 12% overall).

**Leak audit against discoverer round 3, item (1).** The Q11 features do **not** use any scored user's later slates.
For every row, `r5b_expo.exposure_feats` builds the item-factor SVD from (a) train impressions with event time strictly
before that row's cutoff, plus (b) one target slate per user: that user's FIRST target event at the cutoff. The user
profile is (a) plus the row's own slate. At VAL_DAY=4 and at eval, (b) is exactly the scored event's own slate (one
event per user). In TARGETS=all training blocks, a row from a user's later target event sees that user's first target
slate, which is earlier than the row, never later. The +0.00175 is therefore leak-free as defined. The earlier residual
tests (`r5b_expo_stack.py`, `r5b_expo_feats.py`) also added only the VAL_DAY=4 first-event slates.
(`r5b_bilin.py TRANS=1` added all day-3 events to the *fitting* state for A, but scored validation with one slate per
user, so the scored numbers are clean.)
Q18 note: this bag saves rank averages only (`pt2tsx24e_pva_bag.npy`, `pt2tsx24c_pva_bag.npy`). Saving
probability averages needs a rerun (about 35 min val, about 45 min final). That is queued after the eval files.

## Q5 (30 Oct): repeat-row specialist. DEAD (+0.00000 global, on tsf20 and on the team blend)

Scripts: `r5l_q5_spec.py` (LightGBM on `in_hist_cnt > 0` rows only; the val model is trained on the
`pt2tsx24_Xtr` repeat rows, 81,320 rows at CTR 0.296, with early stopping on an inner 20% user split),
`r5l_q5_eval.py` (blend and bootstrap), `r5l_q5_inspect.py` (counts). Logs: `logs_r5l/q5_spec_val.log`,
`logs_r5l/q5_eval.log`. Peak RAM under 1 GB (chunked memmap reads).

Extra features, all pre-cutoff, built from cached columns with exact algebra. The sphere vectors have norm 3 and the
SVD vectors norm 1 (checked: 9.000 and 1.000 on rows where the whole history is the candidate), so removing the
candidate's own clicks is exact. LOO taste: `sph_hist_loo`, `sph_full_loo`, `sph_roc_loo`, `svd_mean_loo`, plus the
inflation terms. Competitor LSE over the other 9 candidates for sph_roc, ft_roc, postU and postJ logits (and the
candidate's score minus it), the number of other repeat candidates, and count/recency interactions (decayed counts at
6/24/168 h, count fractions, age − time since the last click, ui skips, and so on). Blend on repeat rows:
`logit p' = logit p + a·(logit p_spec − logit p) + d`, with (a, d) chosen on one user fold (a 0–1, d −0.6…+0.6) and
applied to the other. 150-draw paired user bootstrap.

| arm | within-repeat AUC | global on tsf20 (0.81308) | bootstrap | global on team (0.81421, kept rows) |
|---|---|---|---|---|
| tsf20 itself | 0.68543 | – | – | – |
| specialist, 141 + 33 extra | 0.68366 | 0.81308 (−0.00000) | [−0.00002, +0.00001] | −0.00001 [−0.00003, +0.00001] |
| specialist, 141 only | 0.68443 | 0.81309 (+0.00000) | [−0.00002, +0.00002] | −0.00001 [−0.00003, +0.00001] |
| val-only residual on logit(tsf20), 2-fold by user | 0.67414 | 0.81308 (+0.00000) | [−0.00000, +0.00001] | −0.00000 [−0.00002, +0.00001] |

**Reading.** A model that sees only repeat rows can't beat the GBDT's within-repeat ranking (0.684 vs 0.685), and
the LOO taste columns carry little gain (`svd_mean_loo` 0.6%; the top feature is `postU_pclick` at 41%). The
cross-fitted intercept shift d comes out at 0 or −0.1 on every fold. So the repeat-vs-non-repeat calibration is
already optimal, and the 0.0129 "non-repeat positive below repeat negative" pair loss is irreducible given these
inputs: it is the variance of repeat clicks, not a level error. Repeat-row specialists are closed. No eval files or
submission were built (the pass criterion was not met).

**Eval family written:** `data/l1/tsfx24e_ev.npy` (529,390 rows, aligned with `data/final_Rev.npy`; same bag on
`data/final_*`, training cutoffs days 1–6, rounds ×1.1; Spearman 0.9905 with `tsf_k24_ev`). Peak private memory
5.06 GB during the final bag (LightGBM Dataset streamed via `lgb.Sequence`).

**Team greedy, held-out (`r5b_team_greedy_valonly.py`, same 2×2 event folds as `team_greedy.py`):** with tsfx24e
**0.81501** vs without **0.81407**: **+0.00094**, folds +0.00092 / +0.00090 / +0.00116 / +0.00077 (all > 0). On
full validation the greedy gives tsfx24e 30 of 48 weights (plus mnl_tsf_k16_seed1 5, mnl_warm_k12_seed0 4,
L_mnlsf_k20 9). On the board ≈ validation + 0.0137 mapping, that is about 0.8286. Still short of the 0.8304 line, so
the MNL exposure nets come next.

**MNL net with a share-only exposure branch (`r5b_slatenet_expo.py`, seed 0, tsn24 cache, 8 epochs, last epoch):**
val **0.81463** vs the same net without exposure (`pt2tsn24_mnl_tsf_k24_va_seed0`) **0.81289**: **+0.00174**. The
branch g = MLP(38 exposure features) is added to the 10 candidate logits only, and the no-click logit is unchanged.
It's the best single model we have on validation. Files: `data/pt2tsx24e_mnlx_tsf_k24_va_seed0.npy`. The final net
is training (`logs_r5b/mnlx_final_s0.log` → `data/mnlx_tsf_k24_ev_seed0.npy`).

**Board-ready CSV (not uploaded): `submission_r5b_expo_blend.csv`** (`r5b_blend_small.py`, log
`logs_r5b/blend_small.log`). It has 529,390 rows, the same rowids as `submission_team_greedy.csv`, and Spearman
0.996 with it.
The full `r5b_team_greedy.py` run and the expo-net seed-1 val run were both **reaped by Claude Code for low system
memory** during the API pause (another executor's jobs were running). Per the harness rule they were not restarted
automatically. The light blend uses the families the full team greedy picked (`r5b_team_greedy_valonly.py`) plus the
exposure net:
- Held-out (2×2 event folds): with the exposure families **0.81517** vs without **0.81398**: **+0.00119**, folds
  +0.00125 / +0.00112 / +0.00129 / +0.00109.
- Full-val weights: tsfx24e 19, mnlx_tsf_k24_s0 15, mnl_tsf_k16_s1 3, mnl_warm_k12_s0 4, L_mnlsf_k20 7, val 0.81521.
- Previous team blend ≈ 0.8141 val / 0.827633 board, so the expected board is **about 0.8289–0.8292** under the stable
  +0.0137 offset. That is a +0.0013 to +0.0016 step, still about 0.0012 short of the 0.830441 line.

Rerun when memory allows: `python r5b_team_greedy.py` (full pool, writes `submission_r5b_team_greedy_expo.csv`;
about 1 h, 1 GB). Seed 1 of the net: `LOSS=mnl SEED=1 TAG=mnlx_tsf_k24 CACHE_PRE=spec/pt2tsn24_ DATA_DIR=data python
r5b_slatenet_expo.py val`, then `final` (about 2.5 GB val, 4.5 GB final).

## Q19 (30 Oct): group-matched WARM companions. DEAD (the standalone ft gain doesn't reach the stack: +0.00003 to +0.00006 residual, −0.00005 to −0.00009 swap)

Scripts: `r5l_q19_sampler.py` (the two-level sampler), `r5l_q19_calib.py` (κ), `r5l_q19_ft.py` (warm fine-tune at one
cutoff, same cache path as `pipeline.get_ft`), `r5l_q19_sphfit.py` (copy of `sphere_fit.py` with `--ftag/--kappa/--seed`),
`r5l_q19_eval.py` (standalone + residual), `r5l_q19_swap.py` (swap). Logs are in `logs_r5l/q19_*`. Peak RAM was 1.5 GB.
Frame: VAL_DAY=4, K_SVD=14, WARM_W=0.5, production sphere-fit recipe; 2 seeds per arm.

**Sampler.** Item groups come from k-means K = 20 on the 23-d impression SVD (popularity factor dropped). π_u is the user's
group shares, shrunk with 5 pseudo-counts to the global shares. e_u is the mean factor of the user's impressions. Each slot
draws g ~ π_u, then an item ∝ w_i·exp(κ·e_u·f_i) within g (SIR over 16 proposals). **Leak:** the basis, the groups, π_u
and e_u use only train impressions with event time < c (asserted). w_i is production's label-free rate. The default
popularity path reproduces the cached production fine-tune bit for bit (max |ΔV| = 0, checked after the edit).

**Calibration (day 4, users with ≥ 30 impressions).** Exposure cos: warm-up clicks +0.244; popularity companions +0.003.
Group companions: κ = 0 gives +0.154, κ = 2 +0.189, κ = 4 +0.221. Real slates: shown +0.256, clicked +0.354.
- The click − companion gap: real slates +0.098, κ = 0 +0.089, κ = 2 +0.054, κ = 4 +0.022.
- The companions' within-group shift matches the real +0.095 only at κ ≈ 6.
- So κ ∈ {0, 2, 4} brackets the target.

**Results (seed 0 / seed 1; 200-draw paired user bootstrap).**

| test | κ = 0 | κ = 2 | κ = 4 |
|---|---|---|---|
| ft exposure content: R² of ft PCs 8–13 from the impression basis (pop 0.283) | 0.257 | 0.252 | 0.249 |
| 14-D `ft_roc` within-event Δ (pop 0.7834) | +0.0026 / +0.0028 | +0.0031 / +0.0029 | **+0.0033 / +0.0033**, CI [+0.0026, +0.0039] |
| `ft_full` within-event Δ (pop 0.7786) | +0.0038 / +0.0037 | +0.0042 / +0.0040 | +0.0043 / +0.0043 |
| `ft_full` standalone global Δ | +0.0045 | +0.0050 | +0.0052 |
| 8-sphere `sph_roc` within-event Δ (pop 0.7944 / 0.7936) | +0.0000 / +0.0005 | −0.0003 / +0.0008 | −0.0000 / +0.0009 |
| **residual LGB on logit(tsf20) + arm's 8 K14 cols, seed-avg global Δ** | +0.00003 [−0.00006, +0.00012] | +0.00001 [−0.00007, +0.00011] | +0.00006 [−0.00004, +0.00014] |
| **swap: tsf20 X with its 40 ft/sph/svd_roc cols dropped + arm K14 cols, from scratch, seed-avg Δ** | −0.00009 [−0.00026, +0.00007] | – | −0.00005 [−0.00024, +0.00011] |

**Reading.**
- The spec's stage-2 gate passes on paper (`ft_roc` within ≥ +0.002). The popularity companions did push exposure into
  the 14-D `ft` vectors, and the fix gives a cleaner, better standalone taste score.
- But the 8-sphere, the strongest taste column, is unchanged within seed noise (seed-to-seed spread 0.0007; round 2:
  "the sphere is already clean").
- The GBDT does not gain in either frame. The residual over tsf20 is +0.00006 at best. The swap, where the two arms
  compete on equal terms, is ≤ 0.
- So the GBDT already reads the taste the better `ft` carries from `sph_*`. Whatever exposure the old `ft` held was not
  hurting it (and Q11's explicit exposure columns supersede it anyway).
- The bar was ≥ +0.0002 with CI > 0. It isn't met in any arm, so no family rebuild is worth the 6.6 GB.

**Left in place.** `pipeline.py` has an opt-in `WARM_EXPO=1 WARM_KAPPA=κ` switch (cache tag `_w0.5s1t0x{κ}`). The default
is unchanged (verified). It is kept only so the gate can be reproduced. Don't use it in production. Day-4 K14 files:
`data/ft_c1737676800_k14_r0.4_c0.35_e8_w0.5s1t0x{0,2,4}[_seed1].npz` and
`data/sphfit_c1737676800_k14_q19{pop,x0,x2,x4}_s{0,1}.npy`.

## Q26 (30 Oct, executor): heavy-user taste structure, real VAL_DAY=4, residual on the Q11 bag. DEAD

Scripts: `r5l_q26_feats.py` (features, `data/r5l_q26_va.npz`, 47 s, peak 1.8 GB), `r5l_q26_resid.py` (GBDT residual
gate), `r5l_q26_clogit.py` (1-parameter conditional-logit gate). Logs: `logs_r5l/q26_feats.log`, `q26_resid.log`,
`q26_clogit.log`. Segment: h_len 20 and ≥ 50 pre-cutoff impressions = 16,921 of 47,928 val events (35%), 169,210
rows. These users have a median of 28 pre-cutoff clicks and 12 pre-cutoff slates. Bag on the segment: row AUC 0.8422,
within 0.8328. All inputs are strictly pre-cutoff (click log + own slates before C4).

**Features (8-sphere prod vectors `s` and ft k14 `f`, unit rows; 89 columns incl. dmax).**
- disp: resultant length R, mean pairwise cos, cos × R, n clicks.
- last: last-10 / last-3 taste cos and their difference from the all-click cos.
- kern: kernel taste log-mean-exp(k(cos − 1)) for k = 4 and 12, max cos, top-3 cos.
- mix: spherical 2-means. Max cos to a centroid, weighted soft-max, minor-centroid cos, minor weight, separation.
- skip: cos to the mean skip vector, click − skip contrast, max cos / kernel to the last 5 slates' skips.
- beta: per-user β_u, cross-fitted on odd/even slates, MAP-shrunk (pooled 6.1 on s; 5–95% 4.4–7.6), β_u × cos.
- mnl: per-user 8-d / 14-d conditional-logit taste vector on own slates, prior N(β0·q_roc, 4I).

**Standalone, heavy within-event AUC.** All-click mean cos 0.8248 (cache sph_roc 0.8241) beats every richer form:
2-means lse 0.8160, max 0.7803; kernel k4 0.8184, k12 0.7885; last-10 0.8077, last-3 0.7628; per-user MNL 0.8157;
click − skip contrast 0.8223. More recent or more local taste is worse. Heavy users' taste is one static centroid,
and the mean of ~28 clicks is already its best estimate.

**Gate 1, GBDT residual on all rows** (init logit(bag), tsf20 cache + one family, NaN outside the segment, 2-fold by
user, 2 seeds, 150-draw paired user bootstrap, vs the cache-only residual):

| family | Δ global vs none [95% CI] |
|---|---|
| disp | +0.00003 [−0.00006, +0.00012] |
| last | −0.00010 [−0.00020, +0.00000] |
| kern | −0.00008 [−0.00018, +0.00001] |
| mix | −0.00005 [−0.00017, +0.00005] |
| skip | −0.00005 [−0.00014, +0.00006] |
| beta | +0.00000 [−0.00011, +0.00009] |
| mnl | +0.00002 [−0.00008, +0.00012] |
| all 89 | −0.00005 [−0.00017, +0.00009] |

(The residual frame itself costs −0.0011 vs the raw bag, but the comparison is paired. A heavy-rows-only residual is
invalid on a rank-average bag: it refits that segment's scale and global falls to 0.704.)

**Gate 2, conditional logit on heavy clicked events** (11,073 events): S = a·logit(bag) + θ·x, cross-fitted, vs the
a-only control (a = 0.62). Every one of 37 columns is inside ±0.0009 within, and no CI excludes 0 on the positive
side. Best: mix_f_minor +0.00042 [−0.00022, +0.00114], skip_f_recmax +0.00034, mix_s_minor +0.00033. At 35% of
events and about 0.5 global per within, that is ≤ +0.0001 global.

**Twin null:** not run. No arm shows a real-data signal to discount, so it can't change the verdict.

**Verdict: DEAD.** No candidate reaches +0.0003 global, and nothing is close to a CI above 0. The round-6 heavy-user
gap (−0.0013 at 1.5 SE) isn't a taste-structure gap: multi-modal taste, β_u, recency, dispersion, skip-taste and
per-user MNL vectors are all already absorbed by the bag or are worse than the click mean. What remains is likely
noise (1.5 SE) or the twin's too-strong β (round 7: the twin is about 0.016 easier than real with the real recipe),
which shows most on users with the most clicks. Q7 (per-user β_u in the item fit) loses its premise: per-user β_u
adds +0.00000 [−0.00011, +0.00009] here. No production spec.

## Q23 + Q16 (30 Oct, executor): two-level exposure columns and the pooled learned choice metric, as residuals on the Q11 bag, real VAL_DAY=4. Both DEAD

Scripts: `r5l_q23_common.py` (the Q11 basis as arrays, same definition as `r5b_expo.exposure_feats`, asserted equal on
ex_cos), `r5l_q23_feats.py` (Q23 columns + Q11's 38 columns), `r5l_q23_bil.py` (Q16 fit), `r5l_q23_resid.py` (GBDT
residual gate), `r5l_q23_clogit.py` (conditional-logit gate). Logs: `logs_r5l/q23_feats.log`, `q23_bil.log`,
`q23_bil_glob.log`, `q23_resid.log`, `q23_clogit.log`. Peak RAM 1.7 GB.

**Leak check.** Groups, p(g), group counts and e_u use only train rows with event time < c4 (impressions; labels never
read), pre-c4 clicks (warm-up/history, h_ts < c4) and the scored slate. The Q16 metric A is fitted on the first events
of days 1-3 only (each with features as of its own cutoff); val labels never enter any fit.

**Q23 columns** (Q11 basis at c4, k-means K = 20 on the 8,000 most-shown items, dims 1-19): `g_grp` (categorical),
`g_lpi` = E[log π_u(g)] under Dirichlet(5 p(g) + counts) (+ `_rel` = minus log p(g), `_dmax`), `g_exgrp` = e_u·m_g and
`g_exwin` = e_u·(f_i − m_g) (raw and |e_u|-normalised, + dmax), `g_nsame`, `g_cosg` = cos(f_i, m_g). Standalone within
(single-click events): g_exgrp 0.5705, g_lpi_rel 0.5718, g_lpi 0.5696, ex_cos 0.5696, g_exwin 0.5093, g_nsame 0.5452.
The fact-2 split replicates: the group level carries the signal, the within-group tilt almost none.

**Q16 fit** (z = b_t·taste + b_r·rep + e_uᵀA f_i, 11-way softmax, exposure only in the candidates). Rank choice on
day-3 within (fit days 1-2; taste+rep 0.79471):

| basis | r=4 | r=8 | r=12 | full 23×23 |
|---|---|---|---|---|
| per-cutoff + Procrustes to c4 (cos 0.35 / 0.54 / 0.72 for days 1/2/3) | +0.00423 | **+0.00544** | +0.00541 | +0.00483 |
| one global (c4) basis, e_u as of c_d | +0.00459 | +0.00584 | **+0.00621** | +0.00581 |

A is strongly off-diagonal (|offdiag|/|A| 0.40-0.61). Standalone val within 0.553-0.570. So the metric is real and
pooling works standalone, but see below: none of it is new over the bag.

**Gate 1, GBDT residual on all rows** (init logit(bag), tsf20 cache + Q11's 38 columns + arm, 2-fold by user, 2 seeds,
300 rounds, 150-draw paired user bootstrap). Residual frame: none 0.81344, q11 0.81343 (bag 0.81455).

| arm | vs q11 (cache + Q11 cols) [95% CI] | vs none (cache only) |
|---|---|---|
| q23 (all 14 cols incl. categorical g_grp) | +0.00006 [−0.00005, +0.00017] | +0.00007 |
| **q23_nocat** (13 cols, no g_grp) | **+0.00015 [+0.00004, +0.00025]** | +0.00015 [+0.00000, +0.00031] |
| q23_core (lpi, lpi_rel, lpi_dmax, exwin, exwin_dmax, nsame, grp) | +0.00012 [+0.00001, +0.00022] | +0.00013 |
| bilold (r5b day-3 full A, the "+0.0005" column) | +0.00003 [−0.00006, +0.00010] | +0.00003 |
| bil_r4 / r8 / r12 / full (per-cutoff, pooled) | +0.00006 / +0.00003 / +0.00006 / +0.00004 (all CIs span 0) | ≤ +0.00007 |
| bilG_r12 / full (global basis) | +0.00000 / +0.00002 | ≤ +0.00003 |
| all (q23 + bilA_r8 + bilG_r12 + bilold) | +0.00010 [−0.00002, +0.00021] | +0.00011 |

**Gate 2, conditional logit** (S = a·logit(bag) + θ·x, x centred within event, cross-fitted by user, 30,154 clicked
events; plus the share-only global shift z0 + (θ/a)·x on every row):
- Q23: g_lpi_rel dWithin +0.00027 [−0.00003, +0.00061], dGlobal +0.00003; g_nsame +0.00020 / +0.00006; g_lpi +0.00015 /
  +0.00008 [−0.00003, +0.00016]; all 6 together +0.00017 / +0.00008 [−0.00004, +0.00018]. No CI above 0.
- Q16: every bilinear column is within ±0.00014 within and ±0.00002 global (bilA_r8 −0.00014 / −0.00002; bilG_r8
  +0.00006 / −0.00001; bilold +0.00003 / −0.00000).
- Reference: ex_cos (already in the bag) +0.00022 within, −0.00001 global. So the bag's exposure term sits at its
  optimum, and the new columns are indistinguishable from re-feeding it.

**Verdict: both DEAD.** The pass bar (≥ +0.0003 global, CI > 0) isn't met by any arm. Best is q23_nocat at
+0.00015 [+0.00004, +0.00025], half the bar, and the clogit gate doesn't confirm it (+0.00008 global, CI spans 0).
Q16's "+0.0005 not in Q11's production features" was measured over tsf20 with Q11's blocks as residual columns. Over
the real Q11 bag (GBDT with per-factor products, interactions and 4 models) the off-diagonal metric adds ≤ +0.00007,
even though pooling makes it +0.0008 better standalone on day 3. The trees already approximate eᵀAf from the
diagonal products and blocks. No production spec. Optional, below the bar: if the Q11 bag is rebuilt for another
reason, the 13 non-categorical Q23 columns are cheap and worth about +0.0001 (one gate, CI > 0); not worth a rebuild on
their own. Q20 closes with Q23.

## Q31 + Q28 + K24 team greedy + Q29 (30–31 Oct, overnight chain `logs_r5b/night_driver3.sh`). DONE; board 0.829024

Logged by the coordinator on 31 Oct: the executor that ran the chain was stopped by the usage limit at 23:26, and the
chain finished on its own at 02:01.

- **Q31 (cache fix): DONE.** K24 final cache rebuilt; `docs/R5_LOOP/diag/r9_cachek.py` K24 max |diff| 1.91e-06
  (`logs_r5b/cachek_k24.log`). `pipeline.py` CACHE_X final now writes `data/final_meta.txt` (K_SVD + flags), and the
  chain asserts `K_SVD=24` before running.
- **Q28 (bag rounds): DONE, kept.** Early-stopped n* about 440 rounds (`data/r5b_q28_nstar.json`). Held-out bag
  0.81487 vs production tsfx24e 0.81455: **+0.00033**, all 4 folds positive; full-val +0.00034 [+0.00016, +0.00051]
  (`logs_r5b/q28_val.log`). The final family is `tsfx24g` (`data/l1/tsfx24g_ev.npy`).
- **mnlx_tsf_k24 seeds 0 and 1:** val 0.81459 / 0.81455; finals rebuilt on the K24 cache.
- **Team greedy (`r5b_team_greedy.py`, `logs_r5b/team_greedy_final.log`):** held-out team **0.81538** vs no-expo
  0.81407, **+0.00130**, folds [+0.00131, +0.00117, +0.00151, +0.00122]. Weights: tsfx24g 24, L_mnlsf_k20 6,
  mnlx s0 7, mnlx s1 4, mnl_tsf_k16_seed1 3, mnl_warm_k12_seed0 3, warm_k12 1 (Luka share 0.12). File
  `submission_r5b_team_greedy_k24.csv`. **Board 0.829024.**
- **Q29 (logistic stack): DEAD.** −0.00004 vs Caruana, folds [−5e-5, −3e-5, −7e-5, 0]. Eval Spearman with the
  Caruana file 0.99982. `submission_r5b_team_greedy_k24_q29.csv` is not for upload.

## Q18 (31 Oct, gate executor, Round 6): share-only recombination on the tsfx24g exposure bag. DEAD

Script `r6b_q18.py`, log `logs_r6b/q18.log`. Light (< 1 GB, 1 min). No raw scores were saved by Q11/Q28, so the
rank bag `pt2tsx24g_pva_bag` (val 0.81489) is mapped to probabilities by isotonic regression, 2-fold by user (that
map alone costs −0.00020 global through cross-fold reordering, so compare with a = 0 below, which has the same
calibration). Controls: the no-exposure GBDTs `pt2tsf20_pva_lgb` (0.81308) and `pt2tsx24_pva_lgb` (0.81292).
p_i = P_ctrl(any)^a · P_expo(any)^(1−a) · s_i^expo.

- **The premise fails:** event has-click AUC of P(any) is 0.66937 for the exposure bag against 0.66954 (tsf20) and
  0.67013 (tsx24) for the controls. The exposure model doesn't contaminate P(any) in any measurable way.
- Fixed a, vs a = 0 (same calibration): a = 0.5 +0.00004 (tsf20) / +0.00005 (tsx24); a = 1 −0.00004 / +0.00000.
- Cross-fit a (0.2–0.6): vs the calibrated bag −0.00012 [−0.00027, −0.00001] (tsf20) and −0.00010
  [−0.00022, +0.00001] (tsx24); vs a = 0 +0.00001 / +0.00003; within-event +0.00000 (shares unchanged by design).

**Verdict: DEAD.** ≤ +0.00005 at any a, below the +0.0001 gate. The has-click side of the bag is as good as the
control's.

## A6 / Q17 step 3 (31 Oct, blender, `r6_q17_wgreedy.py`, `logs_r6/q17_wgreedy.log`): eval-volume weighted greedy. DROPPED

Val events re-weighted so the user's pre-cutoff impression count (log2 bins) matches eval's (eval users have about 2x
the impressions; bin weights 0.46 to 3.7, label-free). Caruana run unweighted and weighted on the same 2x2 event folds
over the 0.81538 pool. The unweighted plain held-out folds reproduce the board file exactly (0.81457 / 0.81622 /
0.81510 / 0.81561), so the pool and folds are the same.

- Weighted greedy vs unweighted, eval-weighted held-out AUC: **−0.00000**, folds [−1e-5, −1e-5, −1e-5, +2e-5]; plain
  AUC −0.00000. Pass needs ≥ +0.0002 on all folds: **FAIL**.
- Side finding: the eval-volume-weighted held-out AUC is 0.8250–0.8271 against 0.8146–0.8162 plain, about +0.0112. Most of
  the stable board-minus-val offset (+0.0137) is the eval impression-volume mix, not the model.
- Verdict: the greedy weights don't depend on volume. Q17 steps 1–2 and Q24 need a day-6 tsf K24 cache plus a Q11
  bag (a 6.6 GB rebuild), and Q24 only pays if the day-6 slope triples. They stay behind A3/A4 in the rebuild queue.

## Q14 (31 Oct, gate executor, Round 6): SGNS item2vec on click sequences, residual over the tsfx24g bag. DEAD (near miss)

Scripts: `r6b_q14_sgns.py` (features), `r6b_q14_gate.py` + `r6b_gate.py` (shared Round 6 residual harness). Logs:
`logs_r6b/q14_feats.log` (first, SGD run), `logs_r6b/q14_probe.log`, `logs_r6b/q14a30_feats.log`, `logs_r6b/q14_gate.log`.
Peak RAM 1.9 GB (gate), 2 GB (features).

**Frame (`r6b_gate.py`, used for every Round 6 Track B gate).** Same as `r5l_q23_resid.py`, re-pointed at the current
bag: init_score = logit(`pt2tsx24g_pva_bag`) (val 0.81489), inputs = tsf20 cache + Q11's 38 exposure columns + the
arm, 2-fold by user, 2 seeds, 300 rounds, 150-draw paired user bootstrap vs the `q11` arm (no new columns), plus the
delta on 4 user-hash quarters as the fold check. The `q11` reference arm scores 0.81393 global (the residual itself
costs −0.001 against the bag, as in Q23); arms are read against it.

**SGNS.** gensim isn't in the venv, so this is a torch skip-gram: dynamic window 5, 8 negatives from unigram^0.75,
subsampling t = 1e-4. Sequences: each user's pre-c4 clicks in time order (history entries with h_ts < c4, deduplicated,
plus 3,144 logged clicks not seen in any history): 824,827 tokens, 52,218 users, 49,930 items (≈ 16 clicks per item).
- The word2vec-style batched SGD (lr 0.025 per pair, 5 epochs) under-trains here: within 0.514 (cos), useless. A
  probe (`q14_probe.log`) shows SparseAdam lr 0.01 still climbing at 4 epochs, so the gate run is SparseAdam lr 0.01,
  batch 8192, 30 epochs (val-cos monitor printed every 5 epochs as a diagnostic; the epoch count was fixed in advance).
- Standalone within-event AUC on val rows (D=16 / D=32): cos to mean history 0.746 / 0.719, max 0.705 / 0.681, mean of
  last 3 0.702 / 0.676, in·out dot to mean history 0.728 / 0.699, to last click 0.648 / 0.630. ft_hist is 0.765.
  Spearman(sg16_cos, ft_hist) = +0.78: SGNS mostly re-learns the co-click space.

**Gate** (each arm = 5 columns per dim + in-slate `_dmax`):

| arm | vs q11 [95% CI] | quarters | within |
|---|---|---|---|
| sg16 | +0.00009 [−0.00005, +0.00017] | +16 / +9 / +3 / +9 e-5 | +0.00012 |
| sg32 | +0.00004 [−0.00007, +0.00011] | +12 / +10 / +6 / −13 e-5 | −0.00004 |
| sg16 + sg32 | +0.000095 [−0.00005, +0.00021] | +17 / +10 / +6 / +6 e-5 | +0.00019 |

**Verdict: DEAD, a near miss.** Best arm +0.000095, under the +0.0001 bar, and the CI spans 0 (P(>0) 0.92, all four
quarters positive). Order information adds little over the co-click space (Spearman 0.78). Not worth a per-cutoff
SGNS build on its own (training at every cutoff, about 10 min per cutoff per dim). If Track A rebuilds the cache for
something else, sg16 is a cheap rider; the AA-lineage line closes.

## Track A round-6 results (31 Oct, drivers 1–3, logged by the coordinator after the usage-limit pause)

Paired held-out greedy, `r6_team_greedy.py`; the base is the board-0.829024 pool, 0.81538 over 4 folds.
- **A2 warm k14 exposure net (`mnlx_warm_k14_seed0`): KEPT.** **+0.00017**, folds [+0.00016, +0.00021, +0.00023,
  +0.00009], 4/4 positive (`logs_r6/gv_w14.log`), weight 13 of 48. Val-only so far: the K14 warm final cache
  (`data/fw14`) is rebuilding (started 21:34). After that, `logs_r6/driver7.sh` builds the final net and writes
  `submission_r6_w14.csv`.
- **A1 exposure net seeds 2, 3: DROPPED.** The full greedy with them (`logs_r6/greedy_a1.log`, `submission_r6_a1.csv`)
  scores held-out 0.81538, +0.00000. They replace seeds 0 and 1 rather than adding to them. Don't upload the file;
  it's equivalent to the board file.
- **A1b tsfx24g LightGBM seeds 3, 4 (`tsfx24s34g`): DROPPED.** −0.00000, 0/4 folds (`logs_r6/gv_s34.log`).
- **A3 tsf K20/K16 exposure bags: not run yet.** driver3 exited before launching anything, because of a race in the
  gate's stale-lock check (fixed in `r6_ramgate.sh`). It is re-queued in `logs_r6/driver7.sh` after the warm final.

## Q32 + Q33 (31 Oct, gate executor, `r6b_q32_feats.py` / `logs_r6b/q32_gate.log`): residual over tsfx24g. DEAD (near miss)

The click reaction in the sampler is real (discoverer round 10), but as columns it doesn't add to the bag:
- recency-weighted profiles (h3, h10, h30), click-weighted, and grp5 are all −0.00001 to −0.00007;
- Q33 recent-click group: +0.00006 [−0.00007, +0.00014];
- everything together: +0.00010 [−0.00003, +0.00022], P(>0) 0.91.

The CI spans 0, so it's under the bar. Like Q14, it's a cheap rider if the cache is rebuilt for something else.

## Discoverer round 11 (31 Oct): Q39, Q40 closed by diagnostic; Q38 DEAD at step 0

Scripts: `docs/R5_LOOP/diag/r11_drift.py` (Q39, Q40) and `r11_q38_step0.py` (Q38). Outputs are next to them (`.out`).
All ran through `r6_ramgate.sh`, < 2.5 GB, < 6 min. Family audit → QUEUE_A B1 (warm GBDT + exposure + Q28, central
+0.00008) and B2 (bcex_warm_k14, +0.00004).

- **Q39, no-click drift over days: DEAD.** The user-day has-click residual covariance by day lag matches the twin's static
  c_u (L1 −0.00735 vs −0.00724, L6 −0.00679 vs −0.00743, SE about 0.0002–0.0005). Recent-window has-click rates
  (24 h / 72 h), the last event's has-click and the day trend are each within ±0.00001 global over tsfx24g.
- **Q40, delay × exposure: DEAD.** Q11 base columns × log1p(hrs_since_cut) as clogit residuals over tsfx24g: each
  ≤ +0.00010 within (CI spans 0), ±0.00001 global; all 9 together +0.00022 [−0.00001, +0.00050] within, −0.00001
  global.
- **Q38, per-user exposure slope: DEAD at step 0.** Per-user, per-half (pre-C4 days 0–1 vs 2–3) ridge clogit slopes
  on the exposure score. Each world uses its own pre-C4 impression SVD, and slopes are kept for 3,824 users with ≥ 5
  clicked events in each half. The split-half correlation is the test, with the twin as the null:

  | score | real | twin | real − twin [95%] |
  |---|---|---|---|
  | ex_cos | +0.086 | +0.062 | **+0.025** [−0.013, +0.068] |
  | ex1_17 | +0.053 | +0.067 | **−0.015** [−0.065, +0.034] |

  The pass bar is +0.10. Per-user exposure slopes are as unreliable on real data as under the twin's constant a, so
  there's no a_u signal to build a column from. No gate was written.
  - Side note: the real global slope is higher than the twin's (+0.357 vs +0.281 on ex_cos). That's a twin
    calibration detail for Q27, not a production lever: the bag learns the slope itself.
  - Robustness, MINE=3 (8,473 users, `r11_q38_step0_m3.out`): real − twin −0.016 [−0.053, +0.013] (ex_cos) and
    −0.031 [−0.057, −0.001] (ex1_17). Still no excess.

## Q15 + B1 + A2 k14 seed 1 (31 Oct 23:05, coordinator log)
- **Q15 eval-strength item exposure factors (`logs_r6b/q15_gate.log`): DEAD.** gf +0.00000 [−0.00013, +0.00010],
  gfB −0.00005, gfcos −0.00007.
- **B1 warm GBDT exposure bag `tsfxw14g` (`logs_r6/gv_b1.log`): KEPT at the lowered gate.** +0.00005, folds [+8e-5,
  +4e-5, −2e-5, +9e-5], 3/4 positive. Standalone val 0.81419. The final is chained in driver9 → `submission_r6_b.csv`.
- **A2 warm k14 seed 1 (`logs_r6/gv_w14s1.log`): DROPPED.** +0.00000 over seed 0 (2/4).

## Discoverer round 12 (1 Nov): metric, carry-over, calibration, delay, item trend. Nothing ≥ +0.0005; carry-over is noise

Scripts and outputs: `docs/R5_LOOP/diag/r12_{calib,carry,delay,delay2,trend3}.py` (+ `.out`). All < 1 GB, no ramgate
needed. Base everywhere: the r6_b rank blend on the 47,909 shared VAL_DAY=4 events (global 0.81567).

- **Metric (INSTRUCTIONS.md):** one ROC AUC over all rows of the public set, which is a random **row** subset (~30%).
  It's not per event. Eval is each user's first event at or after the cutoff, and the eval window runs **7 days**
  (delay up to 167.9 h).
- **The 0.48× carry-over is noise, not a val/board mismatch (Q42).** On val, the k24 → r6_b delta is +0.00025, with an
  event-bootstrap SE of 0.00007 on 47.9k events. Scaled to the public set (~15.9k events), the SE of a board delta is
  about **0.00012**. The board's +0.000106 is −1.2 SE from expectation. The exposure step (+0.00122 val, SE 0.00012 →
  board SE about 0.0002) scored +0.00139, which is +0.8 SE. Both are consistent with 1:1. Two more checks:
  - The eval-cohort-weighted val delta (delay × h_len × u_imp) is +0.00026, the same as the plain one.
  - The eval rank change k24 → r6_b is 0.87× the size of the val change (std of rank diff 0.0111 vs 0.0128). The
    within-event share is 0.89 on both.
  - **Reading:** small Track A additions are worth about their held-out value. Don't halve them. Single board readings
    of steps under +0.0003 can't be told apart from noise.
- **Has-click stake (Q41).** Share-only (P(any) constant) costs −0.0151. An oracle has-click indicator gives +0.065.
  The stake is large, but it isn't learnable from what we have (5b T6, Q18, Q39).
- **Cross-event recalibration of the blend (Q41): DEAD.** 2-fold by event, 3 repeats, deltas vs base:
  - isotonic P(any) on S_e: −0.00040;
  - LightGBM event P(any) on blend stats + 10 context columns: −0.00079 (context only: −0.00077);
  - 2-parameter a·log S + T·log share: −0.00022;
  - row-level LightGBM calibrator: −0.00208.
  The rank blend's cross-event order is already at a local optimum.
- **Delay cohort (Q43): DEAD.** Eval has 9.4% of its events at > 72 h, which VAL_DAY=4 can't hold.
  - Has-click is flat in delay (0.620–0.638), and the blend's P(any) tracks it (0.626–0.633). Eval predicted P(any) at
    > 72 h is 0.638–0.643, in line.
  - Scaling P(any) for delay ≥ 24 h or ≥ 48 h by ×0.8–1.25: the best is +0.00003.
  - `final_Xtr` covers hrs_since_cut up to 144 h, so final mode isn't extrapolating.
  - Within-event AUC falls with delay (0.821 → 0.773), but it's flat at h_len 20 (0.834 → 0.833). That's selection of
    light users, not taste drift.
- **Item exposure trend in the target slates (Q44): DEAD.** Three columns, two of them in eval-file territory (other
  users' label-free target slates): pre-C4 last-24 h share, all-target-slate count, ±12 h local target-slate count.
  Each has within AUC 0.500 and residual −0.00002 to −0.00003; all together −0.00002 [−0.00006, +0.00003]. The sampler
  doesn't track a time-varying item appeal.
- **Pitfall found (applies to any residual gate):** a logit-offset residual on an **in-sample isotonic** calibration of
  the blend is biased upward. Pure noise scored **+0.00038 [+0.00028, +0.00046]**, because random tie-breaks inside
  PAV pools beat the rank order there. Use probit(rank) or cross-fitted calibration as the offset (`r12_trend3.py`);
  with that, noise gives −0.00000.
- **Family correlation (input to Q45):** global Spearman on val:
  - tsfx24g vs mnlx_k24: 0.9926 (within-event 0.977);
  - tsfx24g vs mnlx_w14: 0.981 (0.955);
  - tsfx24g vs tsf_k24 without exposure: 0.992.
  Everything in the pool is a single lineage, ≥ 0.98.

## Q45 step 0 (1 Nov, Track B executor, Round 6): independent lineage at near parity. DEAD at step 0 (3 lineages)

Scripts: `r6b_q45_seq.py`, `r6b_q45_knn.py`, `r6b_q45_dae.py`, scorer `r6b_q45_score.py`. Logs: `logs_r6b/q45*.log`,
drivers `logs_r6b/q45_driver{1..5}.sh`. Outputs moved to `data/q45/` (out of the team-greedy glob, so they don't
leak into Track A's VALONLY runs). VAL_DAY=4, row order `pt2tsx24e_Rva`; leak-safe (pre-cutoff impressions, labels
and clicks only, plus the scored slate and its own history). Peak RAM ≤ 2.5 GB each, all under `r6_ramgate.sh`.

Within-event Spearman = Pearson of in-slate ranks, pooled. That definition reproduces round 12: mnlx_w14 vs tsfx24g
0.981 global / 0.955 within; mnlx_k24 0.9926 / 0.977.

| lineage | representation / model | standalone val AUC | vs tsfx24g global / within | vs r6_a1 global / within |
|---|---|---|---|---|
| 1 `q45seq` | raw sequence net: slate + 20 history clicks + last 60 impressions (attention), item embeddings from scratch, 11-way MNL, every pre-cut event as-of-event, D=32, 5 ep | 0.5601 (epoch 1 0.601, then falls: train loss 2.07 → 1.02, memorisation) | 0.059 / 0.066 | 0.059 / 0.068 |
| 1b `q45seqr` | same, regularised (D=16, WD_EMB 0.1, drop 0.3, 3 ep) | 0.5845 | 0.118 / 0.069 | 0.122 / 0.073 |
| 2 `q45knn` | kNN / co-occurrence: item-item co-click cosine vs own history, user-kNN in exposure and click space, raw counts → LightGBM (2 bags) | 0.6291 | 0.288 / 0.202 | 0.291 / 0.203 |
| 3 `q45dae` | Mult-DAE (multinomial denoising AE) over the user's pre-cut click set + impression channel, D=128, 50 ep; cross-fitted 7-parameter MNL for P(any) | 0.6765 (AE logit within-event AUC 0.6685) | 0.435 / 0.403 | 0.436 / 0.404 |

Bar: standalone ≥ 0.810 **and** within ≤ 0.95. All three pass the decorrelation half by a wide margin and miss the
strength half by 0.13 to 0.25. Paired held-out team greedy (`r6_team_greedy.py VALONLY=1 NEW=q45`, the knn bag via EXTRA):
the greedy gives all four families zero weight. cand − base **+0.00000**, folds [0, 0, 0, 0] (0/4).

**Reading.** The signal is almost all within-event taste: tsfx24g within-event AUC 0.8025, while item CTR alone is
0.527 and user-level counts ≤ 0.54. Taste needs a denoised low-rank item geometry, and with about 16 clicks per item
nothing but a factorisation of the click/exposure matrix recovers it. Free embeddings trained on the choice loss
memorise (lineage 1). Neighbourhood scores are too noisy (kNN within 0.61, the best single column). An AE over
click sets reaches 0.67 (SGNS in Q14 0.746, ft_hist 0.765). Any model strong enough to clear 0.810 has to estimate
the same latent taste, and that pushes the within-event Spearman back to ≥ 0.95. The ≤ 0.95 / ≥ 0.810 corner looks
empty for cheap builds, and HistNet/SASRec/ChoiceNet-free fell short the same way. No B3 item; no candidate.

## Q9 (1 Nov, gate executor, Round 6, `r6b_q9.py` / `logs_r6b/q9.log`): full-slate context over the tsfx24g bag. DEAD

Event mean / std / max over the 10 candidates of 76 varying base columns (26 per-event constants skipped), plus the
within-slate z-score, as residual columns over the tsfx24g exposure bag (q11 control: global 0.81393, within 0.80177).

| arm | cols | vs q11 | boot 95% | P(>0) | quarters | within |
|---|---|---|---|---|---|---|
| ms | 152 | +0.00007 | [−0.00003, +0.00017] | 0.86 | +17, +2, +12, −2 (e-5) | +0.00016 |
| msx | 228 | +0.00007 | [−0.00004, +0.00018] | 0.85 | +13, +6, +7, +3 | +0.00015 |
| **full** | 304 | **+0.00004** | **[−0.00011, +0.00016]** | 0.65 | +10, +3, +5, −3 | −0.00002 |
| z | 76 | **−0.00000** | [−0.00015, +0.00012] | 0.35 | −8, +4, 0, +3 | +0.00018 |

Every CI spans 0 and the best arm is +0.00007, under the +0.0001 bar. The GBDT already gets most of the slate context
from its `_dmax` / `_rk` / `_ev*` columns. AA's 64-d context head isn't something our pool is missing.


## A3 tsf K20 / K16 exposure lineages (1 Nov, `logs_r6/driver3.sh` via driver7). Both KEPT at val-only gate
- **K20** (`tsfx20g` bag + `mnlx_tsf_k20` net, `logs_r6/gv_k20.log`): **+0.00015** held-out, folds [+1.8e-4, +1.3e-4,
  +2.4e-4, +4e-5], 4/4. Finals built (K20 final cache in `data/fk20`, 02:25–03:30).
- **K16** (`tsfx16g` + `mnlx_tsf_k16`, `logs_r6/gv_k16.log`): **+0.00026**, folds [+2.5e-4, +3.0e-4, +1.6e-4, +3.4e-4], 4/4.
  The final cache has been building since 04:21.
- Each was gated against the board-0.829130 pool without the other. driver7's combined greedy (`submission_r6_all.csv`)
  measures them together after A4.

## A4 SLATE=1 `_tr` co-show columns in the exposure bag (`tsfx24slg`, `logs_r6/gv_sl.log`). DROPPED
−0.00000, folds [0, −3e-5, +1e-5, 0], 1/4. Without Luka's leaky `_all` pair, the co-show columns add nothing over the
exposure bag. No final was built.

## Q25 (Fable H3) + H4 (1 Nov morning, Track B drivers, coordinator log). Both DEAD
- **Q25, generator-exact MNL family (`mnlq25_tsf_k24_seed0`, `logs_r6b/q25_greedy.log`).** Strong on its own (val
  0.81474), but the paired team gate gives **−0.00000**, folds [0, −1e-5, +1e-5, 0], 1/4. The greedy gives it weight 3
  but it adds nothing: the pool already captures it.
- **H4, the delay-72h+ risk check (`logs_r6b/h4_delay.log`, VAL_DAY=2 K14).** Per-cohort intercepts are small. The
  cross-fit global gain is +0.00003 [+0.00000, +0.00006] for a shift and −0.00000 for an affine fit. The largest
  shift is +0.042 z at 72–96 h (t 2.7). No correction is worth applying; the risk to the eval tail is negligible.

## H5 (Fable): per-item utility scale in the sphere fit (`r6b_h5_iscale.py`, `logs_r6b/h5_i*.log`). Borderline in the scorer; gated 1 Nov: DEAD (see the last section)
Within-event val AUC of the structural scorer, VAL_DAY=4 K14: control 0.7942; shrink λ 1 / 3 / 10 / 30 → 0.7947 / 0.7949 /
0.7951 / **0.7952** (+0.0010 at λ 30; ls sd 0.06). That just meets the +0.0010 within bar, but it is a gain inside one
component, not on the team. Next: fitted log-scales as a residual column over tsfx24g (probit-rank base, 4 folds). It
needs an agent to wire it up. Expected team gain at most about +0.0001.

## Discoverer round 13 (1 Nov ~11:00): exposure coverage proxy, and how to pick the final file

**Coverage (details in QUEUE_A "round 13 audit").** Every family the kw greedy picks has the exposure term except
Luka's (share 0.15). A synthetic-exposure proxy (`diag/r13_proxy.py`) under-reads a real family by about +0.0001
(calibrated on K16). It puts **Luka's sf K24 pair with exposure at +0.00015 (4/4)**, about +0.0002 to +0.0003 real
→ **B6**, a rebuild on our machine from `origin/claude-dev`. tsf K28 / K14 with exposure: +0.00003 / +0.00001 → B7
(low). Warm GBDT k12, the BCE net, mnl_big and mnl_reg with exposure, and Luka's plain K14–18 files: ≤ +0.00001
(dead). Blend-space variants on the kw pool (`diag/r13_blend.py`): probit-z averaging +0.00001 (4/4), 144 Caruana
steps +0.00000. Luka's lineage is distinct because of its fine-tune (all-click LOO query + log clicks), not its seed
(`diag/r13_corr.out`: L_sf_k24 vs tsf_k24 within 0.973; pipeline seed alone 0.994).

**Final-file choice (`diag/r13_split.py` / `.out`).** Simulation: 100 random row splits of the 47,909-event val set,
30% public / 70% private, matching INSTRUCTIONS.md ("split randomly", ROC AUC over all rows, **final ranking = private
AUC**).

| pair (our candidate files) | rank corr | full-val diff | sd of public diff | sd of (public − private) diff |
|---|---|---|---|---|
| kw − k | 0.9998 | +0.00005 | 0.00005 | 0.00007 |
| kw − w | 0.9996 | +0.00009 | 0.00006 | 0.00008 |
| kw − r6_b | 0.9990 | +0.00028 | 0.00010 | 0.00014 |
| kw − r5b k24 (board 0.829024) | 0.9984 | +0.00053 | 0.00012 | 0.00017 |
| one file, public − private level | | | | 0.0028 |

The sd of a two-file difference grows like about 0.0045·√(1 − ρ). Fable's 0.0013 (`r5_split.py`, c2 vs c3) holds for
two *unrelated* models (ρ near 0.92). It does not hold for our candidates, which are blends of one pool at ρ ≥ 0.998
with sd 0.00007 to 0.00017. Recommendation:
1. **Pick the final file by held-out team score**: the newest candidate CSV with the largest held-out gain whose
   folds are 4/4 positive, today `submission_r6_kw.csv`. Don't swap it for a sibling with a higher public score: for
   pairs this close, a public gap below about 2 × 0.0001 is noise, and the private set (70%) is 2.3× less noisy than
   the public one. Picking the best public score among N near-equal files only fits public noise.
2. **Use the board as a veto only.** Upload a new candidate. Keep it if its board delta over the previous best is
   > −2 sd of the public diff (about −0.0002 for a +0.0003 step, −0.0003 for an H1 blend). Drop it only when the board
   contradicts held-out by more than that.
3. **H1 or other new-lineage blends** (ρ against kw about 0.99 to 0.995): diff sd is about 0.0003 to 0.0005. Their
   board reading is noisier, so require held-out ≥ +0.0003 on 4/4 folds before trusting it. Never upload their CSVs
   as they are.
4. **Before the 4 Nov deadline, the last upload should be the chosen file.** If the platform lets the team mark the
   final submission(s), mark the best held-out file, plus the second-best different-lineage blend if two are
   allowed. If it uses the last or best-public upload, upload the chosen file last. Adarsh should check which rule
   applies on the team page.
5. **What the noise means for the top 15.** Our level against another team's has public − private sd about 0.0013
   (unrelated lineages). So the expected kw board of about 0.8294, 0.0014 under the 15th line, is about 1 sd on the
   private set, not a fixed deficit. Every real +0.0003 held-out moves the private odds by roughly 8–10 points. This
   is why B6 and H1 still count, even though no single board reading can confirm a step under +0.0003.

## H5 gate + Q36 + Q34 (1 Nov ~10:25, Track B gate executor). All three DEAD

Base everywhere is probit(rank), per round 12. GBDT frame: `r6b_gate` over the tsfx24g bag with init = probit(rank(bag)).
On that base the q11 control scores 0.81470 (0.81393 on the logit base). Arms are compared with q11, with a 150-draw
user bootstrap and 4 user-hash quarters. Bar: ≥ +0.0001 with CI > 0.

- **H5, per-item log-scales at λ 30 (`r6b_h5_gate.py`; logs `logs_r6b/h5_gate_light.log`, `h5_gate_gbdt.log`).**
  Light frame: a 4-fold-by-user logistic residual over probit(rank(r6_kw)), 479,090 rows, base 0.81595. Raw and centred
  ls give −0.00000 / −0.00001. Interactions with the blend's centred score: ls·zc −0.00002, expm1(ls)·zc
  **−0.00003 [−0.00007, −0.00001]**. The null (ls permuted over items) gives +0.00001.
  GBDT frame:
  - ls + ls_c: −0.00008 [−0.00017, −0.00000];
  - adding sph_roc·exp(ls) with its rank and delta: −0.00001 [−0.00009, +0.00008];
  - null: −0.00008.

  **Reading:** the +0.0010 within gain inside the structural scorer doesn't carry to the team. The scales are about 0.06
  sd, close to the noise floor, and the pool's multi-K taste columns already absorb the difference.
- **Q36, warm-up weight 1 with an outside option.**
  - Twin step (`r7_lab2.py ARM=warm1_sph`, `logs_r6b/q36_twin.log`): global 0.82668 / within 0.81544, against the
    prod baseline at 0.82709 / 0.81562. That is **−0.0004 global**.
  - Real data (`r6b_q3436_sph.py`, VAL_DAY=4 K14, production sphere-fit recipe): the control (prod start, the same code)
    reproduces 0.7942 within. Results: ft `_w1s1t0` start + warm_w 1 → 0.7942 (+0.0000); with an outside option on the
    warm pseudo-slates (c0 + c1·z_u, z_u = the user's logged has-click logit) → 0.7945 (+0.0003).
  - Column gate (`r6b_q3436_gate.py`, `logs_r6b/q3436_gate.log`; sph q·v, `_dmax`, `_rk`, no-skip): matched control
    +0.00002; w1 −0.00002; **w1 + outside +0.00003 [−0.00006, +0.00011]**, quarters [+13, +6, −3, −6] e-5. Net of the
    control, that is +0.00001.
- **Q34, cheap version (no new fine-tunes).** The existing day-4 K14 `_w0.5s1t0` seeds 0–3 align at cos 0.997. A
  Procrustes-aligned 8-sphere average + sphere fit gives within 0.7945 (+0.0003). Column gate: **+0.00004
  [−0.00004, +0.00012]**, quarters [+2, +10, +6, −4] e-5, so +0.00002 net of the matched control.

  **Reading:** seed noise is about 0 on real data, as on the twin. The overnight K24 heavy build isn't worth its 8–10 h.

No B6 spec. Outputs are in `data/h5/` and `data/q3436/`, outside the team-greedy glob.

## B6 K24: Luka's sf lineage with exposure + Q28 rounds (`lsfx24g` + `mnlx_lsf_k24`, `logs_r6/gv_l24.log`). KEPT at val gate
+0.00010 held-out over the kw pool, folds [+7e-5, +1.1e-4, +8e-5, +1.3e-4], 4/4. The final cache is queued in
`logs_r6/driverB6.sh` (waiting for RAM behind the H1 frame build). K16 comes after, then `submission_r6_kb6.csv`.

## H1 (Fable): Russ-YANG/hw_comp rebuilt at our VAL_DAY=4 cutoff (`logs_r6/rg_driver1.sh`, `logs_r6/rg_lgb.try1.log`). Interim
Their LightGBM (WALS/ALS/SVD + generative + event-aggregate features, 204 columns, 3 day + 3 first frames before 24 Jan)
scores **0.81155** on our exact VAL_DAY=4 rows (479,280), eval-mix reweighted 0.81217. Our best single model is about
0.8146. The prediction write failed on a full disk (14:01). Caches were freed and it is retraining; then the choice
head, then `r6_rg_eval.py` (Spearman vs kw) and the paired gates.

## Discoverer round 14 (1 Nov evening): target design, final-mode recency, objective, self-training, has-click sources. No bomb

Scripts and outputs are in `docs/R5_LOOP/diag/r14_*.py` (+ `.out`). VAL_DAY=4 throughout.
- **Training target design (idea 1).** Round 8 (`r8_wt.out`, same 30%-user light frame) already measured it: first-event-only
  training −0.00029 [−0.00047, −0.00008], eval-mix importance weights −0.00040, non-first ×0.5 +0.00002. Russ-YANG's log
  says the same (eval-mix weights −0.0009, later cutoffs only: flat). TARGETS=all is the right population. DEAD.
- **Recent targets (idea 2, `r14_tgt.py`).** Final mode already trains on cutoffs day 1..6 with targets through 27 Jan
  (`pipeline.py main`). Proxy: dropping the latest cutoff (day 3) −0.00007 [−0.00021, +0.00007]; latest cutoff only
  −0.00034; latest ×3 weight +0.00000. Recency adds little beyond row count. DEAD.
- **Cross-event listwise objective (idea 4, `r14_tgt2.py`).** rank_xendcg over random 500-event query groups:
  0.81156 vs binary 0.81249, **−0.00093** [−0.00119, −0.00071]. Logloss is already the right objective for global AUC. DEAD.
- **Self-training on the target rows (idea 5, transductive, label-free).** Val rows added with soft labels
  (cross_entropy objective), same 30%-user frame. Labels from the same model: **+0.00012 [+0.00002, +0.00021]**. Labels
  from the full-data model: +0.00020, but that is distillation from a stronger model, not information. Lever-sized on a
  single light model, and likely absorbed by the bag and blend. Not a candidate.
- **Has-click from warm-up click density (`r14_warmrate.py`).** Warm-up click rate ÷ train event rate (label-free with
  respect to train labels) has event has-click AUC 0.561 alone (train has-click rate 0.596). As a residual over
  probit(rank(r6_kl24)): +0.00002 [−0.00001, +0.00005]. DEAD.
- **Raw exposure coordinates (`r14_eraw.py`; e_u, f_i as LightGBM residual columns, transductive SVD).** e_u
  −0.00011, against a user-permuted null of −0.00015 (net +0.00004); f_i −0.00060 (overfits). c_u and item appeal don't
  depend on exposure position. DEAD.
- **Transductive refit (idea 3).** Already in production: the exposure SVD includes every user's target slate (x_all).
  Taste factors can't gain from unlabelled slates, because slates are taste-independent (T14, T19; Russ-YANG matching
  AUC 0.508). Closed by argument; no run.

## Discoverer round 15 (1 Nov night): third lineage, other public repos, per-segment blend. No bomb

Scripts: `docs/R5_LOOP/diag/r15_{binorm,segblend,pubcorr}.py`. All under 1.5 GB. Full entries are Q47–Q50 in QUEUE.md.
- **Blend-gain model calibrated on H1:** binormal on probit ranks predicts +0.00147 for kl24 + rglgb; actual +0.00137 (0.93).
- **AA rebuild (Q47): ≤ +0.0001.** AA eval vs r6_rg 0.9717 global / 0.938 within → val r ≈ 0.965 at 0.809.
- **New public repo, ATU (`jancastachova/techarena2026-atu`, public 0.82575):** eval vs r6_rg 0.980 / 0.950 → ≈ +0.0000.
  Read only; their CSV was used for a correlation check only (not blended, not uploaded). Riaz-Ahmad-Butt repo: 0.8166.
- **Per-segment blend weight (Q48): DEAD,** −0.00006 to +0.00001; logistic stack −0.00024.
- **The bar for the next lineage:** 0.8115 standalone at val r ≤ 0.955 vs r6_rg (eval Spearman ≤ ~0.963). Q49 (BPMF /
  factor-diverse rglgb sibling) is the open route that targets the factor stage, where H1's diversity came from.

## R7 R1 (1 Nov 22:46, executor, `logs_r6/r7_driver1.sh`): rg LightGBM seeds 1-3 (`rgsd`). DROPPED
`r7_rg_lgbx.py` (their train_lgb on the cached rg4 frames, float32, seeds set by the wrapper because their `--params`
seed is overwritten). Seed AUCs 0.81155 / 0.81160 / 0.81164; 3-seed bag **0.81181** (seed 0 alone 0.81155); within-event
Spearman vs rglgb 0.988. Paired gate over the rg pool: **+0.00001**, folds [+5e-05, 0, +1e-05, −3e-05], 3/4. The greedy
just moves rglgb's weight to rgsd (14 + 2 against 16 before): seed noise is already averaged out by the blend. No final.

## R7 R6 (1 Nov 22:56, executor, `logs_r6/r7_driver6.sh`): Russ-YANG `gen_p` as its own family (`rggen`). KEPT
Their generative choice score from the existing `gen_<cutoff>` parquets (no build). Standalone val AUC 0.79719;
within-event Spearman vs rglgb 0.902 (val), 0.918 (eval); eval 0 rows missing. Paired gate over the rg pool:
**+0.00012**, folds [+0.00017, +0.00007, +0.00010, +0.00014], 4/4; greedy weight 4/48 (rglgb 12). Eval file
`data/rggen_ev.npy`; goes into the combined R7 greedy (`logs_r6/r7_driver5.sh`). The `wals8b_dot` rider (`rgw8`) is
gated next over rg pool + rggen.
- **R6 rider `rgw8`** (raw `wals8b_dot`, over rg pool + rggen): −0.00000, folds [0, −1e-05, 0, −1e-05], 0/4. DEAD (gen_p already carries it).
