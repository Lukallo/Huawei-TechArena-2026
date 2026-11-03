# osprey R2: top-team forensics (3 Nov ~07:10 UTC)

## 1. Leaderboard history (rebuilt from the 32 committed leaderboard/live.md snapshots on main; history.csv did not exist)
Table: research_notes/2026-11-03_osprey_lb_history.tsv (t, rank, team, score). Window 2 Nov 12:08 -> 3 Nov 05:29 UTC.
| team (rank now) | first seen | now | jumps >= 0.0002 |
|---|---|---|---|
| Latent Space (1) | 0.834673 | 0.834673 | none in the window (its +0.0046 came earlier on 2 Nov) |
| Cybots (2) | 0.834153 | 0.834509 | +0.00027 (2 Nov 17:03) |
| NextToken (3) | 0.834163 | 0.834438 | small steps only |
| CSDT, TU Dublin, Team Signal, What?!, Slopify, free lunch (4-12) | 0.8330-0.8335 | unchanged | none |
| access-1 (10) | 0.831841 | 0.833032 | +0.00091 (2 Nov 13:23) |
| The Dark Triad (11) | 0.832073 | 0.832982 | +0.00034 (2 Nov 22:43), +0.00057 (3 Nov 00:44) |
| PROMETHEUS (13) | 0.832291 | 0.832845 | +0.00055 (2 Nov 22:43) |
| Rererererecommendation (15) | 0.831547 | 0.832727 | +0.00118 (2 Nov 12:38) |
Reading: the top 3 and the 0.833 group were already there before the window; everyone moving now moves in 0.0003-0.0012 steps
(the size of our own blend steps). Nobody has shown a second bomb since Latent Space's.

## 2. Public code sweep (GitHub, 3 Nov)
New names vs the J6 search: Mai1333/Huawei-Tech-Arena-2026-Hackathon (404), krsnkkv/KSL_TechArena (Career Survival Agent track, not
CTR), abraham0-alt/Huawei_test-run (CTR skeleton, pooled-AUC validation, no model or scores). Known: Ife-Ojo, Engr-Riaz (0.8105
reported), ATU (dead for us), YASASHWI70 (J15, dead). No new strong public code since 2 Nov 12:00.

## 3. What the metric rewards (box/osprey_decomp.py, val, pool rows)
Within-event (pos, neg) pairs are ~0.002% of all pairs (30k clicked events x 9 vs 30k x 449k), so pooled AUC is effectively the
BETWEEN-event term alone.
| model | global | within-slate | event-level has-click AUC (score mass) |
|---|---|---|---|
| combo10 (rank blend) | 0.81903 | 0.80664 | 0.67150 |
| J26 K20 MNL probs seed 0 / 1 | 0.81693 / 0.81693 | 0.80416 / 0.80421 | 0.67521 / 0.67447 |
| J39 m (MNL head) / x (GBDT) | 0.81704 / 0.81662 | 0.80460 / 0.80461 | 0.54580 / 0.55062 |
| hybrid: combo10 within-event softmax shares (T 2/5/10/20) x J26 event click mass | 0.80689 / 0.81813 / 0.81715 / 0.81435 | 0.80664 | 0.67521 |
Reading: (a) our rank blend is already fit (Caruana on full-val pooled AUC) to the term that matters; (b) a calibrated MNL single
predicts slate-level propensity marginally better (0.6752 vs 0.6715) but grafting its mass onto combo10's within-event order
loses (-0.0009 best); (c) event-level has-click AUC 0.67 is about its ceiling (YASASHWI70 README says the same on their split).

## Hypotheses for what a 0.8347 calibrated single contains (ranked; with the cheapest test)
H1 Better per-row CHOICE probabilities, i.e. taste estimation closer to the generator (not calibration, not propensity). Test =
    box3's R3: combo10 vs the twin's true-p ceiling by segment; the segment holding most of the gap names the missing piece.
H2 The generator's repeat bonus modelled exactly (history position / age dependence) rather than through in_hist_* columns.
    Test = magpie's R1 twin-fidelity list (repeat bonus vs history position/age is on it).
H3 Item quality/intercepts: if the generator has per-item intercepts our unit-sphere taste ignores, a model with b_i would gain on
    between-event pairs (item popularity crosses events). Test = R1 again (item intercepts are on its list); osprey can test a
    fitted b_i column quickly if R1 finds intercepts.
Not supported by the data: a structural calibration / propensity trick (section 3), or a public-code lineage (section 2).

# R7 taste drift (osprey, box/osprey_drift.py + box/osprey_warmw.py) — NO DRIFT; a warm-up level step that is not a lever
Clicked val events (30,145, days 4-7), every history click h before the event (395,610 pairs, repeats of any candidate dropped),
item vectors = box6 K24 sphere-8 at C4 (out-of-sample for val). contrast = cos(V_clicked, V_h) - mean cos(V_non-clicked, V_h).
| age of h | pairs | contrast | 95% CI (event bootstrap) |
|---|---|---|---|
| 1-6 h | 2,472 | 0.2374 | [0.2206, 0.2504] |
| 6-24 h | 21,903 | 0.2410 | [0.2354, 0.2470] |
| 1-2 d | 34,321 | 0.2417 | [0.2376, 0.2455] |
| 2-4 d | 67,088 | 0.2393 | [0.2358, 0.2425] |
| 4-7 d | 82,680 | 0.2264 | [0.2229, 0.2296] |
| 7-14 d | 131,200 | 0.2241 | [0.2209, 0.2269] |
| 14 d+ | 55,859 | 0.2246 | [0.2202, 0.2287] |
Paired within-event: recent (<48 h) - old (>=7 d) +0.0116 (SE 0.0023, z 5.1); in-window - warm-up +0.0125 (SE 0.0014, z 8.9).
Split by origin: IN-WINDOW clicks (h_ts >= train start) flat 0.2374-0.2417 from 1 h to 4 d (4-7 d 0.2331, inside the CIs);
WARM-UP clicks flat 0.2241-0.2249 from 4 d to 14 d+. So the age curve is a STEP at train start, not decay: warm-up history clicks
are ~6-7% less taste-informative than in-window clicks at every age (a generator / warm-up artefact), and taste does not drift.
Exploit test (per-user ridge on fixed sphere-8, clicks-only LAM 3; within-slate all / delay>=24 h / h1-4):
warm weight 1.0 0.7929 / 0.7722 / 0.7257; 0.8 0.7930 / 0.7721 / 0.7245; 0.6 0.7928 / 0.7721 / 0.7229; 0.4 0.7915 / 0.7709 / 0.7223;
0 0.7311 / 0.6883 / 0.5996. Warm-up clicks are 70% of all clicks: noisier each but too many to down-weight; weight 1 is optimal.
Long-delay events are harder in every arm (0.772 vs 0.793) but NOT because of taste drift (in-window clicks don't decay); no
Kalman / recency column to build. The delay gap R3 found stays unexplained on the taste side.

# R9 long-delay anatomy (osprey, box/osprey_delay.py) — 91% of the delay gap is user-activity SELECTION; items are not cold
Clicked val events: < 24 h after C4 21,968, >= 24 h 8,177. combo10 within-slate 0.8147 vs 0.7851 (gap -0.0296).
Direct standardisation of the >= 24 h group to the < 24 h group's mix of each factor:
| factor | share < 24 h / >= 24 h (key levels) | AUC < 24 h / >= 24 h within a level | gap explained |
|---|---|---|---|
| user pre-C4 clicks (0 / 1-4 / 5-9 / 10-19 / 20+) | 1-4: 0.077 / 0.230; 20+: 0.487 / 0.125 | 1-4: 0.7378 / 0.7369; 10-19: 0.8182 / 0.8124; 20+: 0.8364 / 0.8340 | **+91%** |
| user pre-C4 events (0 / 1-2 / 3-5 / 6+) | 6+: 0.564 / 0.198 | 6+: 0.8333 / 0.8255 | +73% |
| clicked item pre-C4 clicks (0 / 1-5 / 6-20 / 21+) | 0.000/0.050/0.455/0.494 vs 0.001/0.047/0.459/0.493 | same mix in both | 0% |
| zero-click candidates in the slate | 0.995 have none, both groups | | 0% |
| never-shown candidates / slate popularity | none / one bucket, both groups | | 0% |
| joint (clicked-item cold x user clicks x slate cold, 28 cells) | | | +89% |
Reading: val is each user's FIRST event after the cutoff, so users first seen >= 24 h later are mostly light users (1-4 clicks 23% vs
7.7%; 20+ clicks 12.5% vs 48.7%). Inside an activity level the two delay groups score the same. Items are not the issue (candidates
almost never lack history; no new items after the cutoff). So the 'delay' gap is the light-user Bayes limit again (R3 / p7), not a
time effect, and eval's 2x long-delay share just means more light users. Transductive item evidence from eval slates is not
warranted (no cold items to fix).

# R10 warm-up clicks as choices (osprey; box/osprey_sphfit_r10.py = sphfit.py with only the warm-up pseudo-events changed)
Production sphfit already uses the slate-less clicks as pseudo-events (clicked vs 9 companions by GLOBAL impression rate, 10-way, no
outside option, weight 0.5). R10_MODE umix = companions from the USER's own pre-cutoff impression rows; umix_nc = + the no-click
outside option c0. Held-out on magpie's R6 harness (mg_r6_forms.py @d78aaa8; 47,376 first events days 4-6, form (a) mean-dir user):
| item vectors (K24, day-4 cut) | NLL | dNLL vs prod | within AUC |
|---|---|---|---|
| production | 1.73599 | | 0.79539 |
| base (reproduction) | 1.73599 | 0 | 0.79539 |
| umix w0.5 | 1.73548 | -0.00051 | 0.79541 |
| umix_nc w0.5 | 1.73498 | -0.00101 | 0.79541 |
| umix_nc w1.0 | 1.73406 | -0.00193 | 0.79594 |
| **umix_nc w1.5** | **1.73363** | **-0.00236** | **0.79637** |
| umix_nc w2.0 | 1.73779 | +0.00180 | 0.79429 (refit early-stopped, unstable) |
(sphfit's own internal within metric read the opposite way: it uses q - alpha*skip with alpha drifting 0.8 -> 2.2; not comparable.)
Downstream (all 4 val cutoffs refit < each cutoff):
| test | standalone | vs pool + kept | over combo10bag4 |
|---|---|---|---|
| K24 family + G6, _lw control (box6 / box3) | 0.81465 / 0.81470 | +0.00005 / +0.00007 | +0.00000 / +0.00000 |
| K24 family + G6, R10 w1.0 (box6 / box3) | 0.81514 / 0.81523 | +0.00010 / +0.00013 (4/4) | -0.00001 / -0.00001 (0/4) |
| K24 family + G6, R10 w1.5 (box3) | 0.81533 | +0.00016 (4/4) | -0.00001 (0/4) |
| K24 J26 net (expo+G6+L14), production cache, seeds 0/1 | 0.81686 / 0.81681 | | +0.00000 (3/4), w 2.0 |
| K24 J26 net, R10 w1.0 cache, seeds 0/1 | 0.81702 / 0.81707 | | +0.00001 (4/4), w 4.0 |
Reading: R10 is a REAL item-side improvement (held-out NLL -0.0024 at w1.5; +0.0005-0.0006 in a family, +0.0002 in the J26 net, K16/K20
the same per box5), and the first live signal of the day, but combo10bag4 already holds that information (its J26 / J40d nets and the
avgsals line, as J46/J47): net over combo10bag4 is -0.00001..+0.00001 by every route. Open: box5's R10 w1.5 inside the J40d K16 net.

# R17 item-uncertainty scoring (osprey, box/osprey_itemunc.py) — a rare-item tradeoff, flat overall; no fast lane
The pipeline ALREADY integrates item uncertainty: POST_ITEM=1 (production flags) shrinks the expected item vector by the vMF mean
resultant length A8(2 * clicks_i) inside the vMF posterior predictive c8(k_u)/c8(|M_u + b A_i v_i|). R17's new information is a
per-item precision that also counts impressions. Reproduced that score exactly on the pool val rows (b 6.7, c0 3.9) and swapped only A_i;
12 s, 1.2 GB. Within-slate (clicked events) all / events whose CLICKED item has <= 5 pre-C4 clicks, and pooled AUC of p_click:
| A_i | production vectors | R10 w1.5 vectors |
|---|---|---|
| 1 (no item shrink) | 0.7929 / 0.7227 / 0.79841 | 0.7935 / 0.7225 / 0.79913 |
| A8(2 n_clk) (production) | 0.7945 / 0.6446 / 0.79957 | 0.7950 / 0.6437 / 0.80026 |
| A8(2 (n_clk + 0.05 n_skip)) | **0.7946 / 0.6713 / 0.79963** | 0.7951 / 0.6710 / **0.80034** |
| A8(2 (n_clk + 0.1 n_skip)) | 0.7944 / 0.6836 / 0.79950 | **0.7953** / 0.6862 / 0.80021 |
| A8(2 (n_clk + 0.2 n_skip)) | 0.7942 / 0.6983 / 0.79925 | 0.7950 / 0.6975 / 0.79997 |
| A8(2 (n_clk + 0.5 n_skip)) | 0.7937 / 0.7097 / 0.79889 | 0.7946 / 0.7094 / 0.79961 |
| A8(2 n_imp ctr_i) | 0.7890 / 0.6114 / 0.79416 | 0.7893 / 0.6104 / 0.79483 |
Reading: the clicks-only shrink buys +0.0016 within overall but crushes rare-clicked events (0.723 -> 0.645) by pulling rare items'
scores toward 0; counting skips as weak precision recovers most of that (0.67-0.71) but the overall effect is +0.0001 within /
+0.00006 pooled at best, because rare-clicked events are a small share and J40d's rare-item columns are already in combo10. The
item-uncertainty axis is saturated; MC / Laplace forms would refine the same A_i. No fast lane spent.

# R18 amortised item estimator (osprey, box/osprey_r18.py; twin v3 regenerated on box6) — POSITIVE on held-out NLL
Twin v3 = magpie's mg_c4_twin3.py unchanged (one local Linux mem() for its Windows guard), seeded; Vhat cos 0.8330 (= magpie).
Same estimation chain on twin and real: K24 FT recipe (build_ft FT_LOGW 0.3 FT_EPOCHS 16) + R10 umix_nc w1.5 sphfit at C4.
Rotation-equivariant mixer v = unit(sum_k alpha_k(invariants) f_k), f = {Vhat, LOO clicker-profile mean, skipper means in clicked /
no-click events, warm-up clicker mean}, invariants = log counts, norms, pairwise cos; target = truth Procrustes-rotated into Vhat's
frame. Twin 5-fold item-held-out CV cos to truth 0.8300 -> 0.8339 (6-20 clicks 0.8243 -> 0.8289; 21+ 0.9243 -> 0.9279; 1-5 flat);
mean weights clk 0.54, vhat 0.17, skips / warm slightly negative. Applied to REAL R10 w1.5 features (no real labels): magpie R6
harness NLL 1.73100 (guarded 1.73109) vs R10 w1.5 1.73363 vs production 1.73599; within 0.79656 vs 0.79637 vs 0.79539.
Zero-click guard: items with no logged click before the cutoff keep Vhat (the twin has none, the mixer could flip them).
Val fast lanes (box6 + box3) and K16/K20 (box5) running; vectors sphfit_c<cut>_k24_r18{,g}.npy, mixer box6_r18_model.pt.

# R26 user-side mixer (osprey, box/osprey_r26.py) — small NLL gain, flat within, likely absorbed
Same idea for users on twin v3 (items = R18 on the twin), views = clicked-item mean (all / warm-up / in-window), skipped-item means
(clicked / no-click events), exposure profile; invariants = log counts, hours since last click, norms, pairwise cos; target = true U
rotated by the item Procrustes. Twin CV cos to true u 0.8085 -> 0.8095 (+0.0010; +0.001-0.0013 per activity band, light users flat);
mean weights clk 0.82, expo -0.16, the rest ~0. Real (osprey_r26.py eval = a copy of the R6 harness form (a) that takes any user matrix;
it reproduces magpie's numbers to a constant +0.0005 offset from his HMAX cap: production 1.73543, R18g 1.73084): R18g items + R26
users NLL 1.73032 (-0.00052 vs form (a) users), within 0.79664 (-0.00003). The mixer mostly subtracts the exposure profile, which
combo10's exposure block (ex_cos etc.) already prices. Plug-in point if ever wanted: pipeline.py builds the user taste as Qa / Qb
Rocchio means (sph_* / post* features, ~l.341-356); a hook would load a U file there in place of Qa / Qs_sum. Not built: gain too small.

# R27 R18 v2 (osprey) — second pass DEAD; multi-seed mixer a small upgrade
- Second pass (features rebuilt from R18 items, a pass-2 mixer trained on the twin the same way): twin CV 0.8365 -> 0.8356 (-0.0009;
  pass-1's in-sample output already 0.8365 vs its CV 0.8339), mean weight on the pass-1 vector 0.78; real NLL 1.73098 vs R18g 1.73084
  (osprey_r26.py eval). Iteration is saturated.
- Multi-seed: twin v3 regenerated with TWIN_SEED 7 and 8 (local env hooks in mg_c4_twin3.py / _fmt.py, defaults unchanged; same truth,
  new simulated noise; Vhat cos 0.8330 each), each through the same chain (K24 FT + R10 w1.5 sphfit). Mixer trained on the 3 seeds
  pooled (each in its own Procrustes frame; the same item held out in every seed): twin CV 0.8301 -> 0.8349 (+0.0047 vs +0.0039
  single-seed; 1-5 clicks 0.6474 -> 0.6537, 6-20 0.8248 -> 0.8298, 21+ 0.9244 -> 0.9278). Real: NLL 1.73058 / within 0.79687 vs R18g
  1.73084 / 0.79667 (-0.00026 NLL, +0.0002 within). Mixer on box-results: box6_r18ms_model.pt. Not yet tried: choice-NLL loss.
R18 downstream (K24 val fast lane, production family + G6, seeds 1,2; control _lw 0.81465 / 0.81470):
| run | bag | vs pool + kept | over combo10bag4 |
|---|---|---|---|
| box6 _r18 | 0.81603 (+0.00138) | +0.00026 (4/4) | -0.00001 (2/4), w 2.5 |
| box3 _r18 | 0.81609 (+0.00139) | +0.00029 (4/4) | +0.00000 (3/4), w 3.0 |
Absorbed like R10 (the biggest single-family standalone gain of the day, 2.8x R10's, still 0 over combo10bag4): combo10bag4's many
families already average out the item noise R18 removes. Open routes: R18 inside the J40d-K16 net (box5), an all-twins R18 swap combo.
