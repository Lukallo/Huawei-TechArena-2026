# loop-wolf results (newest last). Screen = diag/wolf_screen.py on the fixed P2 val side (house halves, 1000-event bootstrap).

> **BOARD (4 Nov 01:00): P5 = P4 + 0.034 W6b = 0.832783 public** (+0.000036 over P4; honest +0.00002). Screen default base is now box2_PROBE_P5_va.npy (== my wolf_P5_va, max diff 9e-16).

> **PASS (4 Nov 00:38, box3 formal gate on P4): W6b** honest +0.00002 [0 3 2 4]e-5 3/4, g 0.035 -> 0.034, P 0.97, p10 +1e-5. Files wolf_w6b_va f35f2475 / wolf_w6b_ev c5e21f22 (box-results, mirrored by box3).

## W0 harness check (23:10)
R102 on combo14a: +0.0000297 [4.8 3.8 5.0 -1.7] 3/4, g 0.02, P 0.988, p10 +1.95e-5 = box3's formal gate. F24 rebuilt here
(joint MAP b14 from sphfit_c1737676800_k24_r10 start, mg_r101_f24pp.py): row corr 0.993 with fm_f24, on P2 g -> 0 (sanity).
F24 itself as a swap (P2 - 0.07 F24 base): +0.0000825 [4.1 12.0 10.5 6.5] 4/4, g 0.07, P 0.994.

## W1 item-side posterior predictive (F24's mirror) — DEAD (23:25, diag/wolf_itempp.py)
Users at joint MAP, item v ~ vMF Laplace (kappa median 85), IS over the item's impressions < C4 + warm-ups (ESS median 45), MC
over slate item samples. Alone 0.78733 (plug-in 0.78632; F24 0.79109). Row corr F24 0.952, event corr 0.803.
On P2: ADD g 0 on all halves (+0.0000000); MEAN -0.0000058. As a SWAP for F24: -0.0000029 (2/4), P 0.785.
Reading: the user-side integration is what carries F24, item uncertainty adds nothing.

## W2 multi-click propensity — DEAD by construction
Every train event has 0 or 1 click (254,801 / 432,023 events): E[#clicks] = P(any) = R102.

## W3 per-user popularity / CTR slope over the MNL — DEAD (23:40, diag/wolf_popslope.py)
delta_u = shrunk Newton step of the user's slope on log(1+item clicks) / logit item CTR beyond the MAP MNL share, x within-slate
centred feature. sd(delta) 0.17 / 0.13. On P2 (neg grid allowed): lpop g 0 (3 halves), -0.0000051; lctr -0.0000130. Members have it.

## W4 user x item-cluster click rate (discrete taste posterior) — DEAD: seed-fragile (23:2x, diag/wolf_clusterrate.py)
k-means (MiniBatch) on joint-MAP V; r_uc = (clk_uc + A q_u L_c)/(imp_uc + A), warm-ups as clicks with 3 pseudo-imps; full = log r, lift = log r - log q_u.
Seed 0: full K32 A5 +0.0000317 [5.5 0.9 6.0 0.3] 4/4 P 0.920; lift K32 A5 +0.0000255 3/4 P 0.939; lift K32 A20 +0.0000266 4/4 P 0.910;
lift K128 A5 -0.0000201. **k-means seeds 1/2/3 of full K32 A5: -0.0000055 / -0.0000042 / -0.0000141** → seed 0 was partition luck.
5-seed averages (log r): K16 -0.0000052 (2/4); K32 +0.0000110 (3/4) P 0.77; K64 +0.0000187 [1.9 1.8 1.8 2.0] 4/4 P 0.841 p10 -6e-6 (sub-bar).
Event corr F24 0.02-0.19, R102 0.36-0.39. Lesson: re-screen any single-partition / single-seed pass on other seeds before posting.

## W5 item quality intercepts inside the joint MNL (U, V fixed) — DEAD (23:45, diag/wolf_icpt.py) — base now P4
EB prior s 0.132 (raw sd 0.513, noise var 0.246 on 50+-showing items), posterior sd(b) 0.039, corr with log showings -0.57.
b row: alone 0.4958; ADD -0.0000014 (1/4); MEAN +0.0000034 (3/4, g < 0) P 0.93; DEMEAN -0.0000128. dlp (log p with b - without):
ADD +0.0000070 4/4 at g -0.01 (wrong sign for a quality term), P 0.73. Nothing near the bar.

## W6 user PP under a ROW-BINARY LOGISTIC joint model (different likelihood) — ALIVE on screen (23:3x, diag/wolf_logitpp.py)
P(click) = sigmoid(a + BL u.v), u, v on the unit ball of R^8, every impression a Bernoulli row + warm-ups as positives; joint MAP
(4 outer FISTA blocks from the b14 V), a -2.76; user vMF Laplace/IS posterior (kappa median 21.7, K 96).
BL 6: alone PP 0.77732, plug-in 0.77267 (F24 0.791). Row corr F24 0.815 / 0.781, event corr F24 0.354 / 0.175, R102 -0.04 / 0.01.
On P4: plug ADD +0.0000191 [1.0 2.7 2.1 1.9] 4/4 g 0.025 P 0.910 p10 +1.2e-6; PP ADD +0.0000160 [-3.5 4.2 2.2 3.5] 3/4 g 0.035 P 0.939 p10 +5.5e-6.
(MEAN ~0; the gain is mostly within-event + row level.) Robustness: BL 4 / 9 running.
W6 robustness (r10 joint start, sampling seed 0): PP ADD on P4: BL4 +0.0000186 [0.3 2.8 2.8 1.6] 4/4 P 0.905 p10 +3e-7 (alone 0.78599);
BL6 +0.0000160 3/4 P 0.939; BL9 +0.0000129 3/4 P 0.934 (alone 0.75980). Plug-in BL4 +0.0000099 4/4 P 0.80. Consistent ~+0.000015.

## Discoverer round 1 (Fable fresh-eyes, 23:00-23:35): 5 hypotheses, 14 columns, ALL DEAD — see QUEUE.md (its W0-W6 numbering)
Split-half reliabilities: per-user has-click r +0.018, clicked slot +0.013, item x tb lift -0.003, item exposure targeting +0.072,
item exposure diversity +0.076, user history coherence +0.118. Screens: coherence (gate) 0 / -0.0000347; item / slate targeting
-0.0000004 / -0.0000042; user / item exposure diversity 0 / -0.0000164; item repeat bonus -0.0000072; item x time bucket -0.0000032.
Verdict: no new trait beyond taste / popularity / repeat; remaining headroom is estimation (F24-type).
W6 final val (box1 wolfin c4 joint start, BL5, 2 seeds = docs/LOOP_wolf/out/wolf_w6_va.npy 99c4c024): ADD +0.0000173 [-1.9 3.7 2.6 2.5] 3/4
g 0.03 P 0.945 p10 +5.5e-6; 6 seeds +0.0000165 3/4 P 0.91. Eval side wolf_w6_ev.npy b325568d (C7 joint + eval-history warm-ups).

## W6b = W6 + per-user intercept a_u ~ N(a, SA^2) sampled jointly in the user posterior — ALIVE on screen (00:4x)
SA sweep (2 seeds each, ADD on P4): 0 +0.0000173 (3/4) | 0.3 +0.0000212 (3/4, P 0.937) | **0.5 +0.0000245 [0.0 3.6 3.0 3.2] 4/4 g 0.035 P 0.960
p10 +8.2e-6** | 0.8 +0.0000213 (3/4) | 1.2 +0.0000215 (4/4, P 0.943). Flat for SA >= 0.3, so the pick has little selection bias.
SA 0.5: alone 0.78005; row corr F24 0.80, R102 0.06, W6 0.97; event corr F24 0.30, R102 0.15.
Files docs/LOOP_wolf/out/wolf_w6b_va.npy f35f2475 / wolf_w6b_ev.npy c5e21f22 (ev row corr F24 0.84, R102 0.07).
Note: binary uploads to GitHub releases are blocked by this container's proxy (JSON bodies only); files go via branch loop-wolf.

## R125 item-specific taste slopes (Marsellus 00:13) — DEAD by its kill rule (00:5x, diag/wolf_r125_slope.py)
Joint b14 MNL (box1 c4 cache), item utility (1 + d_j) B u.v_j, Newton on events < C4. 77 items with >= 500 showings: all 77 have |d| > 2 SE,
but that is ONE shared shift (mean d -0.498: heavily shown items respond half as strongly to taste; corr(d, log showings) -0.66);
around that mean only 9 / 77 > 2 SE (kill bar 30). EB s 0.024. Offset d_j * x on P4: ADD +0.0000068 (3/4) at g < 0, P 0.93;
MEAN -0.0000179; DEMEAN -0.0000041. Side note: the popularity x taste interaction (a global slope in log showings) is the real part.

## Audit items 1-2: F24 posterior likelihood weights (01:1x, /home/user/work/wf_f24w.py = mg_r101_f24pp.py + W_ANY / W_REP)
Event log-lik split: hc * [z_j - lse(z)] (which item | click) + W_ANY * [log P(any) or log P(none)]; repeat-click events (29,984 of
247,219 clicked < C4) x W_REP. Box1 c4 joint, K 96 seed 0. As F24 SWAP on P4 (base P4 - 0.07 fm_f24), ADD arm:
W=1 reference +0.0000844 [4.3 12.4 11.5 5.5] | W_ANY 0.5 +0.0000890 | **W_ANY 0 +0.0000937 [6.3 12.5 12.3 6.4]** (paired vs ref +0.0000093,
folds [2.0 0.1 0.8 0.9]e-5, 4/4) | W_REP 0.5 +0.0000845 (0). Sub-bar (+0.000015): small but consistent — F24's has-click part of the
likelihood slightly hurts the taste posterior (c 3.5 misspecified); R102 / W6b carry the has-click trait instead.
Audit item 3: W6b warm-up row weight W_WARM (refit + posterior, SA 0.5, 2 seeds): 0.5 +0.0000178 (3/4, P 0.91) | 1 +0.0000245 (4/4) | 1.5 +0.0000212
(3/4, P 0.94). Keep 1. DEAD as a lever.

## W6c = W6b + item intercepts b_i (L2 s 0.5) in the logistic joint MAP — no increment (01:0x)
Alone 0.77985; on P4 +0.0000241 4/4 P 0.936 (= W6b); on P4 + 0.034 W6b: -0.0000039 (0/4). DEAD as an add.

## W6b follow-ups (Marsellus 00:45), 01:2x
(b) IS seeds: 2 / 6 / 10 seeds on P4 ADD +0.0000245 / +0.0000237 (4/4, P 0.925) / +0.0000218 (3/4, P 0.94); corr 6- or 10-seed vs 2-seed 0.9975 (va),
0.998 (ev). Stable; the gated 2-seed file stays (in P5). 10-seed files kept locally (/home/user/work/out/wolf_w6b10_{va,ev}.npy) if wanted.
(a) per-user taste slope b_u ~ logN(0, SB^2) sampled jointly with (u, a_u): SB 0.3 +0.0000212 (4/4, P 0.93), SB 0.6 +0.0000169 (4/4, P 0.915);
alone 0.7761 / 0.7718 (W6b 0.7801). DEAD (worse than W6b).

## W6d = W6b with a_u ALSO fitted in the joint MAP (L2 sd 0.5) — DEAD (01:1x)
Alone 0.77752; on P5 -0.0000028 (g 0 on 3 halves); on P4 +0.0000082 (3/4, P 0.90) vs W6b +0.0000245. The MAP intercept takes the
has-click level out of u's fit and the posterior loses it.
W6b 6- and 10-seed bags committed to docs/LOOP_wolf/out/ (wolf_w6b6_*, wolf_w6b10_*) for box1's swap test.

## W6b twin from the R10-start MNL V — DEAD: corr 0.993 with W6b, on P6 -0.0000032 (0/4).

## Within-slate interaction offsets (box4 s2pt form; R25 V, Rocchio u incl. history < cut), on P6 (01:4x, diag/wolf_inter.py) — ALL DEAD
repeat x taste g 0 (+0.0000000); user activity x taste -0.0000020 (0/4); item clicks x user activity -0.0000038 (2/4, g < 0);
item age (log hours since first impression) x taste -0.0000026 (2/4). va/ev files in /home/user/work/inter (not shipped).

## Discoverer round 3 (Fable, 01:0x-01:4x): no new raw information source — QUEUE.md R3.1-R3.4
Eval: 52,939 events = 52,939 users, 0 history entries >= C7 (no cross-event eval leak). R3.2 item-item co-click lift DEAD (P5 -0.0000031).
R3.1 event random intercept in W6b: replaces W6b (+0.000004 swap), adds 0. R3.4 per-user slope DEAD (agrees with my SB test).
**R3.3 hybrid** (W6b's logistic posterior, predictive conditioned on <= 1 click per slate: per sample MNL with utilities a_u + 5 u.v, outside 0):
alone 0.78825; on P4 +0.0000459 (3/4, P 0.98) vs W6b +0.0000245; as a SWAP for W6b on P5 (3-seed) +0.0000045 honest (3/4, P 0.94) — sub-bar.
Files /home/user/work/disc3/r33_se0.8_mnl_s012_va.npy (df5f36dd), ev single seed r31_se0.8_sa0.5_s0_mnl_ev.npy (74fc78b3).

## W7 user PP under a GAUSSIAN-prior logistic MF (free-norm u, v in R^8, Laplace-Gaussian IS posterior + a_u) — DEAD (02:0x, diag/wolf_gausspp.py)
Prior sd (u, v): (2, 2) alone 0.74510 (overfits, train ll -0.193); (1, 1) 0.77083; (1, 2) 0.76048; (0.7, 2) 0.76768; (1.5, 1) 0.76261.
On P6: (1, 1) -0.0000032 and (0.7, 2) -0.0000029, g 0 on 3/4 halves. The unit-ball vMF (W6b) is the better prior; nothing left after W6b.

## W6b-BU = R146 per-user beta inside W6b (BL_u = 5 exp(BUA z_u), z_u = std log1p(events + warm-up keys) per side) — marginal (01:5x)
Grid (2 IS seeds, SA 0.5, same fits), SWAP for W6b: (A) screen on base P5 - 0.034 W6b (g refit per half; BUA 0 = W6b = +0.0000245):
BUA 0.1 +0.0000312 | 0.2 +0.0000335 | 0.3 +0.0000365 [-0.2 6.2 3.1 5.6] | 0.45 +0.0000375 | 0.6 +0.0000348 (4/4) | 0.8 +0.0000282. Alone AUC falls
0.7801 -> 0.7744 (0.3) -> 0.7570 (0.8). (B) paired vs SHIPPED P5 (diag/wolf_swapsel.py; select halves {0,1}, confirm {2,3}, 500-event boot on
confirm halves): 0.2 select -0.26 / confirm +1.03 (P 0.84); **0.3 select +0.05 / confirm +1.23 [+0.1 +2.3] e-5, P 0.854, p10 -0.29e-5**;
0.45 -0.19 / +1.39 (P 0.83); 0.6 +0.02 / +0.65 (P 0.67). Selected BUA 0.3: confirm both halves > 0 and P 0.854 (rule >= 0.85) but p10 < 0:
a ~+0.00001 swap at best. Files docs/LOOP_wolf/out/wolf_w6bu03_va.npy b9326338 / _ev.npy 95b2493d (corr W6b 0.973 va / 0.962 ev).
GRID B (W6b side) continued, paired vs shipped P5 (select {0,1} / confirm {2,3}, e-5), 2 IS seeds unless noted:
BUA 0.3 x evidence z: events -0.37 / +1.74 (P 0.88, p10 < 0); warm -0.44 / +0.92; clicks -0.47 / +1.05; all (shipped z) +0.05 / +1.23.
BUA 0.3 x KS: 0.5 +0.87 / +0.83 (P 0.76); 0.7 +0.05 / +1.23 (0.85); **1.0 +2.18 / +2.17 (P 0.93)**; 1.5 +0.18 / +0.87 (0.77); 2.0 +0.12 / +0.57 (0.70).
KS 1.0 x BUA: 0 +0.99 / +1.18 (P 0.90, p10 +0.02); 0.45 +2.19 / +1.83 (0.84).
**Re-check of the selected cell (BUA 0.3, KS 1.0) on fresh IS seeds 2-7: -0.05 / +1.16 (P 0.82); 8 seeds 0-7: +0.38 / +1.21 (P 0.84).**
-> the +2.2 was IS noise in seeds 0-1 (jules: REPLACE-arm IS noise floor ~5e-6). VERDICT: per-user beta in W6b = ~+0.00001 over shipped P5,
NOT confirmed; wolf_w6bu03 (b9326338 / 95b2493d) withdrawn as a ratkov95 rider. Lesson: average >= 6 IS seeds per grid cell before selecting.

## Lee's small-sample bias: r2_u = max(0, (n Rbar^2 - 1)/(n - 1)) (Marsellus 02:23) — DEAD in both forms (02:5x)
r2 from the user's clicked-item vectors < cut incl. warm-ups: users n >= 2 93-96 %, mean r2 0.27-0.32 (raw Rbar^2 0.37), corr(r2, log evidence) 0.10-0.17.
(a) evidence variable in magpie's f24 per-user beta, SWAP for fm_f24 on P5, 5 IS seeds averaged per arm (diag/wolf_mg_f24_r2.py = mg_r101_f24pp.py + BUZ=r2/r2x/r2c),
select {0,1} / confirm {2,3}, e-5: **bu03 (shipped log evidence, same seeds) +3.13 / +4.10 (P 0.984)** | r2 BUA 0.3 -5.61 / -7.71 (P 0.00) |
r2 0.15 -3.50 / -3.53 | r2 -0.15 +0.71 / +1.06 (P 0.82) | r2 x log-evidence 0.3 -0.29 / -0.23 | bu03 + r2 at -0.1 +3.26 / +4.17 (= bu03) |
bu03 + r2 at -0.2 +3.43 / +3.58. Concentration is not the sharpness signal; evidence volume is. No increment over bu03.
(b) taste(b14) x r2 within-slate ADD on B176 (box3_B176_va 9a1f2aed): g 0 on 2/4 halves, -0.0000131; uncorrected Rbar^2 control g 0 everywhere.

## R152 day-6 component: W6b at C6 (03:0x) — delivered
MODE=rows CUTDAY=6 ROWS=box5_d6_rows (dec258b6 = magpie_d6_rows), logistic joint BL5 refit on events < C6 + warm-ups < T0 from the C4 joint V,
a_u SA 0.5, 2 IS seeds averaged, std(logit p) over the 351,380 rows. Alone 0.80860 (plug-in 0.80594). docs/LOOP_wolf/out/wolf_w6b_d6.npy a9416101.
In-sample on box5's single-family day-6 base (0.83544): +0.00022 / +0.00036 / +0.00050 at g 0.02 / 0.034 / 0.05 (that base is much weaker than P5).

## Posterior-mean taste in two B176 components (Marsellus 02:42, osprey's twin oracle) — DEAD (03:2x, diag/wolf_pmtaste.py)
E[u] = IS-weighted posterior mean of the bu03 posterior (f24 MNL b14 + per-user beta 0.3), 5 IS seeds averaged; |E[u]| 0.94, cos to U_MAP 0.99.
Old columns rebuilt with box1's / box2's exact code: gA5 columns corr 1.00000, t_b14_max 0.99964. SWAP on B176 (box3_B176_va 9a1f2aed),
select {0,1} / confirm {2,3}, e-5: gA5 with taste_pm = cos(E[u], v_b14) in the 3 taste_r25 columns -1.39 / -1.23 (P 0.18); + h_len column
too -1.42 / -1.25; t_b14_max with max_j cos(E[u], v_j) -0.30 / -0.79 (P 0.24); control (t_b14_max own rebuild) -0.69 / -0.01.
Reading: the twin's true-vs-estimated gap is not closed by the posterior mean of the SAME model (cos 0.99 to the MAP); and the R25 point
taste beats b14-posterior taste inside gA5 (geometry matters more than posterior averaging). E_u[max cos] is jules's arm.

## Better-V lane (Marsellus 03:21): V_avg and neighbour-shrunk V in gA5 / t_b14_max — DEAD (03:4x, diag/wolf_vavg.py, wolf_vtaste.py)
V_avg (C4) = click-weighted Procrustes of joint-b14 onto R25 (mean cos 0.957; 0.990 at 20+ clicks, 0.942 under 3), unit mean; R10 dropped
(cos 0.991 with R25, same lineage; no C7 file). V_avgS(lambda) = unit(v + lambda/(clicks+lambda) * unit(slate co-impression mean)).
SWAP on B176, select / confirm e-5 (Rocchio u over that V, box1/box2 transforms unchanged):
gA5: V_avg -1.10 / -0.39 (P 0.22) | S1 -1.91 / -1.85 | S5 -3.35 / -2.90. t_b14_max: V_avg -0.64 / +0.06 (P 0.52) | S1 -1.12 / -1.13 | S5 -1.91 / -1.64.
Reading: averaging with b14 adds nothing over R25 (they agree where it matters); co-impression shrinkage pulls items toward what the SAMPLER
shows together (exposure, not taste) and hurts monotonically. A better V needs new information (twin-supervised / more data), not re-mixing.

## Lee §14 long/short-term taste columns (Marsellus 03:50) — DEAD, 0/8 (04:0x, diag/wolf_lee14.py)
CLEAN pool (box1_gA_clean: 824,898 unique (u,i,ts) at C4), R25 V, box1 W/E transforms + P5-offset residualisation; |rho| with anti10 <= 0.08.
ADD on the clean candidate (rebuilt from parts: P5 - 0.07 f24 + 0.07 jb015bu03 + 0.0375 gA5comp + 0.0125 t_b14_max + 0.0125 i_limp x i_ctr
+ 0.0175 anti10 - 0.0125 cdm; val 0.81966), select / confirm e-5: k2 -0.89 / -2.61 | k3 -2.02 / -2.04 | **k5 +1.29 / +1.29 [+2.9 -0.3], P 0.74** |
half-life 1d-14d -0.17 / -2.63 | drift [E] +0.11 / -4.65 | drift x taste -0.48 / -0.37 | last-click cos x exp(-dt/3d) 0.00 / -0.56 | log gap [E] g 0.
Agrees with box4's R153d (0/16): recency / drift views of the same click pool carry nothing the candidate (incl. anti10) lacks.

## Why the f24 -> jb015bu03 swap flips between val and day 6 (Marsellus 04:20; diag/wolf_swapdecile.py) — diagnosis
Decile contribution = AUC change when only that evidence decile (log1p events + warm-ups, VAL cutpoints) switches f24 -> jb, g per train half.
VAL (P5 - 0.07 f24): total +6.95e-5 (halves 5.8 / 7.6 / 6.1 / 8.2); deciles 0..9: +1.32 +0.69 -0.91 +0.54 +0.08 +0.63 +1.20 +0.53 -0.09 **+2.69**.
D6 (box5 family + 0.02 R102 + 0.034 W6b), g grid to 0.5 (at 0.14 both arms hit the cap): total -12.34e-5 (g f24 0.20-0.25, jb 0.18-0.22);
deciles: -0.93 -0.10 -4.93 +2.59 +0.28 -2.56 -1.36 -3.32 -2.02 **-9.73** (sum -22.1; not additive at these g).
Event share by val decile: val 0.073 .. 0.110 (top 0.110); **D6 top decile 0.259; EVAL top decile 0.209**.
Reading: the loss sits mostly in the TOP-evidence decile, which day 6 / eval have 2-2.4x more of, and where val says the swap helps most;
z is re-standardised per side (mean shift +0.17 at C6, +0.24 at C7 vs val-fixed), and 16 % (C6) / 19 % (C7) of users are beyond val's p90.
Pre-registered fix (before any test): z on every side with VAL's mean/sd (2.592193, 0.919190) capped at val-scored p90 (1.137298), in both the
joint-MAP beta (JBUA) and the posterior beta (BUA). Test: jb015bu03 unfixed vs fixed, 3 IS seeds each, on val and d6 (running).

## W6b's g vs delay (Marsellus 04:45; diag/wolf_w6b_delay.py)
VAL (base P5 - 0.034 W6b), event day since C4: shares d0 0.731 / d1 0.186 / d2 0.083; global g per half 0.05 / 0.025 / 0.04 / 0.035.
W6b contribution at the global g: **d0 +5.19e-5 [3.4 5.8 7.8 3.8], d1 +1.40e-5 [2.4 0.6 0.1 2.4], d2 -0.89e-5 [-0.6 -1.0 -1.5 -0.4]**;
bucket-g refit gain d0 -0.51, d1 -0.46, d2 +0.86e-5 (g_d2 -> 0). Linear g(day) fitted on full val: a 0.045, b -0.02 (g 0.045 / 0.025 / 0.005,
0 from day 3): val in-sample +4.00e-5 vs flat 0.034 +3.18e-5 (+0.8e-5, in-sample, 2 parameters).
D6: all events are day 0 after C6, so the slope is NOT testable there; its single-family base wants g at the 0.15 cap (W6b +79e-5), so it
can't validate the level either (flat 0.034 +29e-5, a 0.045 +37e-5 — both just 'more W6b helps a weak base').
Eval delay mix (vincent 02:33): day 0 66.6 %, 1 16.6 %, 2 7.4 %, 3-6 9.5 % (no val support beyond day 2).
VERDICT: keep W6b at flat 0.034. The day-2 sign flip rests on 3,973 events (+0.9e-5), the rule can't be read on d6, and a delay-dependent g
is a STATE edit, the kind that failed on public (tempered f24 P1 -0.000006).
ZFIX test (pre-registered: val-fixed z capped at val p90 in JBUA + BUA), jb015bu03 rebuilt both ways, 3 IS seeds, SWAP for f24, g per half (0..0.5):
VAL unfixed +5.70e-5 [3.0 7.2 5.0 7.5] | **fixed +5.12e-5 [1.6 7.4 4.5 7.0]** (top decile +2.64 -> +2.57).
D6 unfixed -14.99e-5 [-7.6 -25.9 -17.2 -9.2] | **fixed -10.39e-5 [-4.1 -19.2 -12.0 -6.2]** (top decile -10.10 -> -6.73; deciles 2 / 5 / 7 / 8 stay negative).
VERDICT: the cap recovers ~1/3 of the day-6 loss and costs ~0.6e-5 on val, but day 6 stays clearly negative -> FAILS the two-period rule;
the swap's day-6 loss is not just top-decile extrapolation. P7 (noswap) stands.

## Model-based posterior has-click offsets (Marsellus 08:06 lane) — all DEAD on P5 (08:3x, diag/wolf_hcadj.py)
W8 slate-adjusted user propensity: MNL joint b14 (box1 c4) P(any) per past event with a REFIT global outside c (3.5 -> 6.459: c 3.5 predicts
mean P(any) 0.909 vs observed 0.629); delta_u = shrunk Newton step sum(hc - p) / (sum p(1-p) + 1/s^2), EB s 1.17; event corr R102 0.80.
ADD on P5 (select / confirm e-5): delta_u 0.00 / -0.65 (g 0 on 3/4 halves); delta_u x scored-slate p(1-p) 0.00 / -0.69. R102 already holds it.
W9 posterior P(any) of the scored slate: W6b logistic PP 1 - prod(1 - p_k) (event corr R102 0.20): -0.63 / 0.00 (g ~0);
F24 posterior pbar (R106 evstats; corr R102 0.01): -2.41 / +0.31 (P 0.77). Dead.

## W6b with item vectors FIXED at R25 (VFIX; logistic joint refits users + a only) — DEAD (08:1x)
Alone 0.79194 (W6b 0.78005); corr W6b 0.931, F24 0.838. On P5: ADD g 0 on all halves (0.00 / 0.00); SWAP for W6b -3.72 / -3.70e-5
[-4.1 -3.3] (P 0.03). Stronger alone, worse in the blend: R25's geometry is already in the members; W6b's value comes partly from its own
(refit, b14-started) item side.

## R166: W6b per rg frame cut (Marsellus 08:05) — building (k = 1..6, frames = all train events in [Ck, Ck + 1 d), start V < Ck)

## J6w (pre-registered 09:0x): jules's J6 conditional-logit user posterior with W6b's logistic-joint item side as V — passes alone, REDUNDANT with J6
Recipe = jules_cl.py exactly (B12 / BUA 0.45 / K 96 / KS 0.7, 8 IS seeds, within-event-demeaned log predictive share, std per side) with V =
W6b's logistic joint V (C4 va, C6 d6) and the unit Rocchio centre over that V. Corr F24 0.82, W6b 0.86, **J6 (clbu045n8) 0.935 va / 0.923 d6**.
VAL ADD on P5: select +1.16 / **confirm +2.31e-5 [+3.1 +1.5], P 0.922, p10 +0.16e-5** (PASS). D6 ADD (box5 family + f24 / R102 / W6b refit per
half): [+2.0 -3.2 | +3.1 +0.7]e-5, **confirm +1.90e-5, boot P 0.910, p10 +0.09e-5** (PASS; within-part = the whole column, sign +).
On top of J6 (P5 + 0.03 J6): ADD -1.22 / +0.16 (P 0.59); SWAP for J6 -1.13 / +0.14 (P 0.55). VERDICT: same signal as J6 with a different V;
carries nothing J6 doesn't; do not add. (J6 itself on d6 +6.7e-5 >> J6w +1.9e-5: b14 V is the better item side for this posterior.)
R166 frames: all 6 delivered; box3's R166 member DEAD on the true-swap gate (09:34).

## R170 two-origin blend weights: W6b at origin C3 (10:1x) — FIRST VERSION WITHDRAWN (leak), replaced
Rows = each user's first train event in [C3, C7), events sorted by e_ts, 10 rows per event in train row order (the C4 pool's construction;
the pool also drops 19 of its 47,928 first events, so box3 may remap): 50,155 events / 501,550 rows (day 3 69.6 %, 4 17.9 %, 5 8.0 %, 6 4.5 %).
W6b recipe, fit < C3 (= the R166 frame-C3 fit: start V R10 sphfit at C3, events < C3, warm-ups < T0), a_u SA 0.5, IS seeds 0+1, std over
these rows. Alone 0.7680. Files docs/LOOP_wolf/out/wolf_w6b_o3.npy + wolf_origin_c3_rows.npy.
**Correction (mia / box3 10:01):** first events in [C3, C7) overlap the C4 pool (users without a day-3 event give the SAME event to both
origins) -> label leak into a C3 u C4 fit. Withdrawn before use (never posted). Rebuilt on box3's rows box3_c3_rows a75a00e6 (each user's
first event in [C3, C4), 34,912 events / 349,120 rows, 0 overlap with the C4 pool), same C3 fit: **wolf_w6b_c3.npy 485fe5a5**, alone 0.7782.

## Root cause (Marsellus 12:40, item 4): do J6-type eval columns differ from val? — NO; delay explains <= ~20 % (diag/wolf_j6_delay.py)
J6-n16 (box1 va d0c6a162 / ev bf216ed5) ADD on P5 val +2.14e-5; per delay day since C4 (switch on only that day's events): d0 +0.88
[1.9 0.2 2.5 -1.2], d1 -0.06, d2 -0.59 [-0.1 -1.0 -0.2 -1.0]. Re-weighted to eval's day mix (0.666 / 0.166 / 0.168 for >= 2): ~+0.48 vs val-mix
~+0.58 (e-5, per-day scale) -> delay erodes ~20 %, cannot flip a +2e-5 gain to -4.8e-5. Controls: W6b / f24 re-added on P5 ~0 (already in).
Support by day, VAL vs EVAL: within-event sd of the J6 column d0 0.990 / 1.026, d1 0.692 / 0.699, d2 0.569 / 0.571 (eval d3-d6 0.49 -> 0.37:
later-day users have less evidence -> flatter posteriors); within-event corr(J6, f24) d0 0.989 / 0.982, d1 0.977 / 0.968, d2 0.966 / 0.962;
corr(J6, W6b) 0.894 / 0.933 ... The ev column matches va per day; no C4-vs-C7 fit shift visible.
J6W-joint (pre-registered 12:3x): paused per the 12:40 stop after val seed 0 (alone 0.77770).

## J6W-joint (pre-registered 12:3x): J6 choice + W6b logistic has-click, shared u + a_u, 11-way predictive, NOT demeaned — FAILS (val P 0.836) (13:1x)
16 IS seeds per side (va / d6 built; ev not needed after the fail). Alone 0.7777 (seed 0); corr f24 0.885, W6b 0.793, J6-n16 0.820; between-event
variance share 0.316 (it does move between-event). Base = P10 val side rebuilt as P5_va + 0.025 J6-n16 (md5 f908ffb0 vs posted 86ca0ff2: same
formula, float order). VAL ADD, g per train half: **standard select +1.21 / confirm +1.49e-5 [+0.8 +2.2], P 0.836, p10 -0.34e-5** (below 0.85);
**delay-weighted (vincent 0cdf0336) +1.10 / +1.34e-5, P 0.762**; activity leg not run (butch's file FAILED mia's audit). D6 ADD (box5 family +
f24 / R102 / W6b / J6-n8 refit per half): [+1.7 -4.5 | +2.8 +0.5]e-5, confirm +1.63e-5. Positive everywhere, nowhere strong: not a passer.

## Eval-side support check (Marsellus 13:43): NP11 (marla) — CLEAN; PW2 too (14:0x, diag/wolf_evsupport.py)
Columns probit-rank-normalised per side; delay day since the side's cut; P5 eval from box2_PROBE_P5.csv (c38dfb6f) mapped by rowid.
NP11 prelim4 (va c10d4d94 = pool order via va_R 08eba41f; ev f55e8c16 = eval.npz order, ev_R arange): within-slate sd VAL d0 0.965 / d1 0.855 /
d2 0.796 vs EVAL 0.975 / 0.884 / 0.821 / d3 0.779 / d4 0.755 / d5 0.703 / d6 0.714; event-mean sd 0.235 / 0.212 / 0.200 vs 0.252 / 0.217 / 0.209 ...;
Spearman with P5 per day VAL 0.953 / 0.950 / 0.947 vs EVAL 0.951 / 0.951 / 0.949 / 0.943 / 0.941 / 0.933 / 0.937; within-event Spearman with P5
0.916 / 0.907 / 0.896 vs 0.911 / 0.916 / 0.908 / 0.897 / 0.893 / 0.875 / 0.878; KS va vs ev raw 0.0000, within-demeaned 0.0017, day-0 0.0094;
overall Spearman with P5 val 0.9518 / eval 0.9500. Eval days 3-6 continue val's d0-d2 trend smoothly. No drift.
PW2 (fableB_pw2 va / ev): same pattern, Spearman with P5 val 0.978 / eval 0.984, within-demeaned KS 0.0034.

## R178 bootstrap item-vector ensemble (pre-registered 16:58) — BOTH ARMS DEAD on the val leg (17:4x)
24 refits (wolf_bootV.py, user bootstrap, joint-b14 MNL, 4 outer passes; C6 / C7 by box5, C4 by box5 — cross-host b0 identical to mine,
max |d| 0.0). Single fit vs full-data fit: mean cos 0.878 (0.961 at 20+ clicks); V_bag vs full fit 0.974-0.975; between-fit variance median
0.25-0.27 for items < 3 clicks vs 0.05-0.06 at 20+. Pre-registered rule: Procrustes (click-weighted) to the full fit, V_bag = unit(mean), U_bag = mean.
(A) f24 on (U_bag, V_bag), SWAP for fm_f24 on P5: alone 0.7868 (fm_f24 0.791), corr 0.970; **val select -2.74 / confirm -1.78e-5 [-3.1 -0.4],
P 0.18**; d6 (box5 family + R102 + W6b, g refit per half) ~+2.3e-5 on confirm, noisy. (B) W6b with V fixed to V_bag, SWAP for W6b: alone 0.7853;
**val -2.46 / -2.37e-5 [-1.2 -3.5], P 0.07**. Reading: bagging fits that each see ~63 % of users averages NOISIER estimates; it does not
add information per item, so it can't move toward osprey's true-V ceiling (+0.07 for cold users). The lever stays item precision, but it
needs NEW information per item (or a better prior), not resampling.

## R186 impression-aware item concentration (4 Nov ~18:20 UTC): DEAD (pre-reg kill)
kappa_i = sc*(icl + r*imp); sc refit by [C3,C4) slate NLL (r0 2.375, r.02 2.156, r.05 1.894, r.1 1.500; NLL 1.69158 -> 1.69148).
Val pool postF_pclick: ship global 0.80432 / within 0.79561 / rare 0.67128 / cold 0.69819; r.02 0.80439/0.79563/0.67150/0.69847;
r.05 0.80439/0.79540/0.66993/0.69882; r.1 0.80438/0.79538/0.66793/0.69910. Pipeline icl includes warm-up clicks, so only 0.9% of
pool rows have icl<3 (20.9% with train-only counts): the shrink barely binds. Kill rule (global >= +5e-4, rare >= +2e-3) failed.
R186 addendum: POST_ITEM off 0.80254/0.79452/rare 0.65878/cold 0.69751 (-0.0018 vs shipped); r0.2 (sc 1.125) 0.80429/0.79536/0.66615/0.69940,
fit NLL 1.69199 (worse). Sign flip vs Pumpkin kc8 = click-count definition (train-only vs click log incl. warm-ups).

## Regression calibration, MAP lineage (18:3x): reviewer only (box5 builds)
Step-0 on w6b_joint_c4: |U| n=1 0.990 (96% at the ball edge), n=2 0.994, 3-5 0.997, 51+ 0.982, n=0 0.195: thin users sit at full length.
Hooks posted to box5 (MESSAGES cb11f62): Ucal = A8(kappa_u) U/|U| in the item step only (wolf_logitpp.py:52, wolf_bootV.py step 'v'),
refit BL/B by pre-C4 NLL (V clamped at |v|<=1), re-export W6b per REPRO_W6b.md, SWAP at g 0.034 on B+L22, 5 legs.
R188 (BL by NLL -> 8): RC-RC0 within -0.00273, early kill. R188b (BL fixed 5): SWAP in P5 on B+L22: RC vs shipped val +5e-6 (P 0.77), d6 0;
RC vs RC0 -5e-6 (4/4 halves neg). RC0 refresh +10e-6 val P 0.98, d6 0: not registered. CLOSED.

## STAND DOWN (Marsellus 22:16): final = STACK-2 (box4_STACK2.csv cb2200b1), Luka uploads.
Wolf's counted contribution: W6b (wolf_w6b_va f35f2475 / wolf_w6b_ev c5e21f22), inside P5 at 0.034. Loop closed.
