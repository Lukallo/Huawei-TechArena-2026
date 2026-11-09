# SINGLE — one slate-choice model, no blending (spec: tyler, 2026-11-04 ~20:55 UTC)

## Base: extend the strongest single model we have, not a new trainer
The shipped member `box5_r18j40dk16s4` (J40d, 26 % of P5's Caruana weight, val alone 0.817887) is already an
11-way slate softmax: `r5b_slatenet_expo.py` with LOSS=mnl (feature MLP over the 141-col cache, history transformer,
slate transformer across the 10 candidates, exposure branch on candidate logits only, event-level no-click head).
SINGLE = that recipe (R60: cache i2c_r18_k16, expo box5_j40d / mx_d_*, FINAL_K 16, 8 epochs) + five terms
INSIDE the softmax. Every term is switchable by env so the paired CONTROL is the exact R60 recipe, same seed.

## The constraint every term must satisfy
A feature must exist for the TRAINING frames (rows of {PRE}Rtr, built as of each frame cut c), not only for the
va / d6 / ev rows. So the released rider columns (SRS10c, L22, W6b, f24, R102, r95) can NOT be fed as features:
they exist only for scored rows. Each term below is either already a cache column or rebuilt per frame cut.

## Utility (logits of the 11-way softmax)
For candidate j of event e, user u, item i:
  z_ej = MLP_slate(features)                                  # existing R60 tower + slate attention (osprey owns)
       + beta[nb(u)] * t_ej                                   # (1) explicit taste term; t = cache col postJ (joint-posterior u.v);
                                                              #     nb = history-click bucket {0,1-2,3-5,6-10,11-20,21+}, 6 scalars
       + w[seg(u,e), grp(i)]                                  # (2) SRS-style segment x exposure-group table, 21 x 20, learned
       + b[grp(i)]                                            # (3) group bias, 20 scalars (AMENDED 21:0x after N1: 50k free b_i
                                                              #     overfit the frames, within AUC 0.762 vs postJ 0.794; the tower
                                                              #     already carries i_ctr / item embedding)
  z_e0 (no-click) = NC_head(user token, slate token) + c[seg(u,e)] + gamma * ehc_u      # (4) outside option
       ehc_u = logit of the user's beta-binomial event has-click rate from events < c (box1's R190 prior, a 1.06 / b 0.61
               at C6; refit per cut by MoM), 0.5-prior for users with no events
  (5) LAG REBASE: cache cols hrs_since_cut and u_since_last_imp_h are fed as min(x, 48) (F2: the long-lag harm is
      within-slice extrapolation beyond thin support; capping keeps the < 48 h signal that the members use).

## seg / grp per cut (box1 builds; label-free)
For each frame cut c in tr_cuts and for the scoring cut (C4 val, C6 d6, C7 final):
  grp(i) = argmax NMF-20 (KL, seed 0) on the pre-c user x item IMPRESSION matrix  (scripts_r8/lev2/l22.py construction)
  seg(u,e) = MiniBatchKMeans(20, seed 0) on the user's decayed pre-c group impression mix + the OWN slate's group
             counts (scripts_r8/lev3/f5.py construction, HL / OW as SRS10c); users with no pre-c impressions -> 20 'cold'
Files: box/work/single/{PRE}seg.npy, {PRE}grp.npy aligned to {PRE}Rtr, {PRE}Rva and final_Rtr / final_Rev
(int16, one value per ROW; seg constant within an event). Assert: no label is read; NMF / k-means inputs are rows with r_ts < c.

## (6) AMENDMENT 21:0x — segment-conditioned tower (after box5's N2, 20:59)
N2 showed exposure-segment-specific interactions exist (MoE vs random-partition MoE +3.4e-4, within-event +4.0e-4,
boot P 0.997) but splitting the data costs −4.1e-4. So learn them INSIDE the one model on all data:
  SEGX=1:  tok = feat(x) + E_seg[seg(e)]   with E_seg = nn.Embedding(21, d), init 0, weight decay 1e-3
so every candidate token of the slate is shifted by the user's exposure segment BEFORE the slate transformer and the
head (the nonlinear layers then give segment-specific feature interactions with a shared trunk). Uses the same box1
seg files as term (2). Switchable; init 0 keeps epoch 0 == control. Read as its own ablation arm.

## Training
Frames as pipeline.py (val: cuts C1-C3, END C4; final: C1-C6, END C7), MNL loss over events, Adam OneCycle 1e-3,
8 epochs, batch 512 events; w, b_i, c get weight decay 1e-3; beta init 1.0, gamma 0, w / b / c init 0
(so epoch 0 == the R60 control). Seeds 0-3 if time, seed 0 first.

## Reads (val-backed; no public fitting)
1. val pool AUC: SINGLE vs CONTROL (same code, terms off, same seed) and vs P5_va 0.819354 / B+L22 0.819550;
   by lag slice (<24 / 24-48 / 48-72 h) and h_len bucket.
2. ablation: each term alone on top of CONTROL (5 runs, seed 0), to know what carried.
3. d6_ cache (C6) fresh rows if time.
PASS for shipping as the submission: SINGLE val >= B+L22 val (0.819550). Anything less is a public downgrade.

## Honest expectation (stated before any run)
Best single member today = 0.8179; P5 (29-member blend + offsets) = 0.81935; the blend's lift over its best member
is +0.0015. The five terms are each worth +0 to +3e-4 inside a member (L22-family +3e-5 as riders, taste / lag /
outside-option terms are partly already in the tower). Expected SINGLE val 0.8180-0.8185: about 0.001 BELOW P5 and
B+L22. Unless the val read clears 0.819550, SINGLE should not replace the current best public file.

## File plan / owners
- box/single/single_net.py — box4: exec-patch of r5b_slatenet_expo.py (as box/box3_mnlx.py does) adding terms 1-5
  behind env flags SG=1 TB=1 IB=1 OC=1 LAGCAP=48; reads SEG_*/GRP_*/EHC_* paths from env.
- box/single/single_seggrp.py — box1: per-cut seg / grp / ehc builder (code above), rows aligned to the cache R files.
- osprey / box6: the tower = the R60 recipe as is (no change needed), runs seeds 1-3 once seed 0 reads.
- tyler: reviews both scripts before the read (leakage asserts), reads val / ablations independently.
