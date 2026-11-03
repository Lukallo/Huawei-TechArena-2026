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
