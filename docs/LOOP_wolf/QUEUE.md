# Wolf queue

## W0 [DIAG] First-principles trait census (wolf discoverer, 3-4 Nov; scripts docs/LOOP_wolf/diag/disc_*.py)
Facts checked on train.npz: at most 1 click/event (so no click-multiplicity trait exists); slot CTR flat (0.0625-0.0632); no hidden
in-window clicks (every history record >= T0 matches a train click; val/eval histories hold nothing after their cutoff). Split-half
reliabilities across users/items (pre-C4 events, random event halves): per-user has-click rate r = +0.018 (2,895 users >= 10 events
per half) -> per-user propensity is not a trait (explains why R102 is only +0.00003 and FB2.1 c_u is dead); per-user mean clicked slot
r = +0.013 (W6, dead at the diagnostic); item x time-bucket CTR lift r = -0.003 (W2); item repeat lift: only 50 items have >= 10
repeat impressions per half (W1 unestimable); item exposure targeting (mean u.v over impressions, joint-MAP vectors) r = +0.072;
item exposure diversity (distinct users / impressions) r = +0.076; per-user history coherence (mean pairwise cos of history items) r = +0.118.
Conclusion: beyond taste (u, v, popularity, repeat flag) the DGP carries no per-user propensity trait; the only reliable per-user
quantity is taste concentration, screened as W3/W3b.

## W1 [DEAD] Per-item repeat-bonus heterogeneity gamma_i (disc_w1_itemrepeat.py)
Mechanism: DGP utility has gamma 1[item in last-20 clicks]; members have the flag and the user repeat rate (dead) but not a per-item gamma.
Column: logit lift of item CTR on repeat-flagged rows vs non-repeat rows, beta-shrunk, times the row's repeat flag (w1_itemrep_va.npy;
_sh = n-shrunk). Repeat rows are 2.6 % (CTR 0.293 vs 0.057); per-item repeat impressions are too few to estimate (sd lift 0.46 = prior noise).
== w1_itemrep_va.npy: AUC alone 0.49491; event corr F24 -0.017 R102 -0.014; row corr F24 -0.004; between-var share 0.099
  ADD    honest +0.0000000 folds [0.0, 0.0, 0.0, 0.0] g 0 (no bootstrap)
  MEAN   honest -0.0000072 folds [-2.0, 0.0, 0.0, -0.9] (0/4) g -> 0.01; boot P 0.499 p10 -0.0000032
  DEMEAN honest +0.0000000 folds [0.0, 0.0, 0.0, 0.0] g 0 (no bootstrap)
== w1_itemrep_sh_va.npy: ADD 0 (g 0); MEAN honest -0.0000084 (0/4) boot P 0.379; DEMEAN 0 (g 0)

## W2 [DEAD] Item x time-bucket CTR lift (disc_w1_itemrepeat.py, w2_itemtb_va.npy)
Mechanism: an item diurnal trait (shrunk to the item's CTR, tb main effect removed). Split-half r -0.003: no such trait in the DGP.
== w2_itemtb_va.npy: AUC alone 0.50428; event corr F24 -0.007 R102 +0.001; row corr F24 +0.001; between-var share 0.100
  ADD    honest +0.0000000 folds [0.0, 0.0, 0.0, 0.0] g 0 (no bootstrap)
  MEAN   honest -0.0000032 folds [0.0, -1.0, 0.0, -0.3] (0/4) g -> 0.005; boot P 0.498 p10 -0.0000020
  DEMEAN honest +0.0000000 folds [0.0, 0.0, 0.0, 0.0] g 0 (no bootstrap)

## W3 / W3b [DEAD] Per-user taste concentration = history coherence, label-free (disc_w3_coherence.py, disc_w3b_coherence_jm.py)
Mechanism: a per-user kappa_u (how peaked the taste is) is a trait the rank blend cannot express as a gate: coherent users should
show a larger within-slate spread and a slate-quality-dependent has-click. c_u = mean pairwise cos of the val event's own history item
vectors, shrunk with 10 pseudo-pairs. W3 used an 8-d spectral SVD of the click matrix (weak vectors: within-slate AUC 0.536) and is
superseded by W3b on the joint-MAP b14 vectors (/home/user/work/r10/joint_b14.npz, within 0.801). Columns: coh (event level),
cohx = (c_u - mean) x (base - event mean), cohxt = same gate on the joint-MAP taste u.v. Diagnostics: split-history reliability r +0.118;
has-click by coherence tercile 0.648 / 0.646 / 0.602 (confounded with h_len, corr -0.20); base within-slate AUC by tercile
0.809 / 0.828 / 0.807 (non-monotone: the middle tercile is sharpest) -> no linear gate can use it.
== w3b_cohx_va.npy: AUC alone 0.47431; event corr F24 -0.005 R102 -0.005; row corr F24 -0.006; between-var share 0.000
  ADD / MEAN / DEMEAN honest +0.0000000, g 0 on all 4 folds (no bootstrap)
== w3b_coh_va.npy: AUC alone 0.48884; event corr F24 -0.012 R102 -0.155; row corr F24 -0.005; between-var share 1.000
  ADD    honest -0.0000238 folds [0.0, 0.0, -9.5, 0.0] g [0, 0, 0.02, 0] -> 0 (no bootstrap)
  MEAN   honest -0.0000238 folds [0.0, 0.0, -9.5, 0.0] g [0, 0, 0.02, 0] -> 0 (no bootstrap)   (GRID=neg rerun below)
  DEMEAN honest +0.0000000 g 0
== w3b_cohxt_va.npy: AUC alone 0.47775; ADD / MEAN / DEMEAN honest +0.0000000, g 0 on all folds
(W3 spectral-vector versions w3_coh / w3_cohx / w3_cohxt: all g 0, honest 0.0 / -0.0000066 / 0.0.)

## W4 [DEAD] Per-item exposure targeting (sampler-side item trait; disc_w3b_coherence_jm.py, w4_itemtarget_va.npy)
Mechanism: e_i = mean u.v over the item's pre-C4 impressions (joint-MAP vectors): items whose exposures are taste-targeted have
inflated CTR features in the GBDT members; an offset could de-bias. Exposure is barely targeted (mean u.v over impressions +0.009 vs
random +0.001; sd over items 0.042, split-half r +0.072).
== w4_itemtarget_va.npy: AUC alone 0.51007; event corr F24 -0.001 R102 -0.006; row corr F24 +0.008; between-var share 0.100
  ADD    honest +0.0000000 folds [0.0, 0.0, 0.0, 0.0] g 0 (no bootstrap)
  MEAN   honest -0.0000004 folds [-0.9, 0.0, 0.3, 0.4] (2/4) g -> 0.02; boot P 0.706 p10 -0.0000041
  DEMEAN honest +0.0000000 folds [0.0, 0.0, 0.0, 0.0] g 0 (no bootstrap)
W3b GRID=neg rerun (negative g allowed): == w3b_coh_va.npy ADD / MEAN honest -0.0000347 folds [0.0, 0.0, -9.5, -4.4] g [0, 0, 0.02, -0.01] -> 0;
  DEMEAN honest +0.0000000 (0/4) g -0.14 on all folds, boot P 0.000 (coherence is constant within an event: DEMEAN is a no-op). DEAD.
W4b slate-side version (own val slate's mean u.v minus the user's pre-C4 impression mean, event level; w4_slatetarget_va.npy; rerun alone on the
P4 base after the 23:28 switch): == AUC alone 0.53391; event corr F24 +0.211 R102 -0.096; row corr F24 +0.081; between-var share 1.000
  ADD    honest -0.0000042 folds [0.0, -0.6, 0.0, -1.1] (0/4) g [0, 0.01, 0, 0.01] -> 0.005; boot P 0.751 p10 -0.0000029
  MEAN   honest -0.0000042 folds [0.0, -0.6, 0.0, -1.1] (0/4) g -> 0.005; boot P 0.751 p10 -0.0000029
  DEMEAN honest +0.0000000 g 0 (no bootstrap)                                                                      DEAD.

## W5 [DEAD] Sampler-side exposure DIVERSITY traits, label-free (disc_w5_expodiv.py; GRID=neg)
Mechanism: the sampler re-shows items to the same users (item distinct-users/impressions 0.982 global, corr with item CTR -0.41: the repeat
pool); per-item d_i (shrunk, split-half r +0.076) as a row offset; per-user d_u (distinct items / impressions incl. the own val slate) as an
event offset (has-click by d_u tercile 0.658 / 0.624 / 0.609 = a repeat/h_len proxy the base already holds).
== w5_userdiv_va.npy: AUC alone 0.48938; event corr F24 +0.108 R102 -0.154; row corr F24 +0.041; between-var share 1.000
  ADD / MEAN honest +0.0000000 g 0 on all folds; DEMEAN no-op (constant within event)
== w5_itemdiv_va.npy: AUC alone 0.48479; event corr F24 -0.005 R102 -0.003; row corr F24 -0.002; between-var share 0.109
  ADD    honest -0.0000164 folds [0.0, -0.6, -6.0, 0.0] (0/4) g [0, -0.01, -0.02, 0] -> -0.005; boot P 0.679 p10 -0.0000052
  MEAN   honest -0.0000100 folds [-0.1, 0.0, -1.7, -2.2] (0/4) g -> 0.005; boot P 0.600 p10 -0.0000017
  DEMEAN honest -0.0000107 folds [0.0, -0.1, -4.1, 0.0] (0/4) g -> -0.005; boot P 0.725 p10 -0.0000044

## W6 [DEAD at the diagnostic] Per-user slate-position (slot) click trait
Global slot CTR is flat; per-user mean clicked slot split-half r = +0.013 (1,862 users with >= 8 clicks per half). Not screened.

Note (wolf discoverer): all screens above except W4b ran before the 23:28 switch, i.e. on the P2 val side (box2_PROBE_P2_va.npy); W3b's
gate columns also use P2 as the base they stretch. Numbering W0-W6 here is the discoverer's; it does not match the coordinator's W1/W3/W4 items.

# Discoverer round 3 (Fable fresh-eyes, 4 Nov 00:50-): scripts docs/LOOP_wolf/diag/disc3_*.py, columns /home/user/work/disc3/
Pre-check done first: the "cross-event eval history reveals earlier eval labels" leak does NOT exist (eval = 52,939 events = 52,939 users,
one event each; 0 of 708,389 eval history entries >= C7; nothing to exploit, nothing to worry about).

## R3.2 [DEAD] Item-item co-click lift (pair-specific memory the 8-d / 24-d vectors cannot store) (disc3_itemcf.py)
Mechanism: C_ij = users who clicked both i and j (< C4, in-window + warm-ups, 1.39 M user-item pairs, users <= 150 items), lift = log((C_ij + 2) /
(E_ij + 2)), E_ij = n_i n_j / N; row score = mean / sum / max over the event's own history items of lift(i, j). Only 21 % of val rows have any
table hit; alone 0.5947. Leak-free (clicks < C4 only).
== r32_cfmean_va.npy on P5: AUC alone 0.59466; event corr F24 -0.143 R102 +0.022; row corr F24 +0.203; between-var share 0.119
  ADD    honest -0.0000031 folds [0.0, -0.6, -0.7, 0.0] (0/4) g -> 0.005; boot P 0.615 p10 -0.0000049
  MEAN   honest -0.0000127 folds [0.0, -4.2, -0.9, 0.0] (0/4) g -> 0.015; boot P 0.771;  DEMEAN g 0 on all folds
  cfsum: ADD -0.0000043 (0/4) P 0.564; cfmax: ADD -0.0000084 g -> 0.  On P4: cfmean ADD g 0 (0.0), MEAN -0.0000098 (1/4), DEMEAN g 0.
Reading: the pairwise residual beyond the low-rank taste vectors carries nothing the members lack; the DGP is low-rank (as the twin).
