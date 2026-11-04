# Already tried / excluded (so lanes below do not repeat them)

Source: docs/RESEARCH_LOG.md, research_notes/2026-11-02_literature_scan*.md, box/MESSAGES.md (4 Nov).

| Idea | Status | Where |
|---|---|---|
| EASE / SLIM / EDLAE, graph filters (GF-CF, BSPM, RP3beta) | scanned 2 Nov, lineage built | literature_scan.md |
| Context-dependent MNL (CDM), choice-set confounding IPW | scanned, cdm member exists (P9 component) | literature_scan.md, MESSAGES 16:55 |
| ExpoMF / deconfounded rec | scanned | literature_scan.md |
| JRC / RCR losses, P(any) recalibration | P(any) recalibration NEGATIVE | literature_scan.md note |
| Hierarchical / group priors (RLFM, Macau), iALS freq-reg, BPMF variance, choice-based MF, BPR view-negatives | scanned round 2 | literature_scan2.md |
| MC-u posterior marginalisation | shipped (postF/postU); +0.00127 structural, ~0 carry into GBDT | RESEARCH_LOG §9 |
| Per-user choice temperature beta_u, per-user c_u | explored; split-half mixed | EXTERNAL_BRIEF_ROUND3 |
| Activity-conditioned (light/medium/heavy) Caruana blend weights (R174) | LOSES, P 0.002 | MESSAGES 13:59 vincent |
| Probability-weighted skips in the user posterior (item-specific weight p_tj for unclicked slate items, exact MNL gradient) + per-user outside utility | SHIPPED as PSKIP / UCU (pskip_exp.py, pskip_iter.py; RESEARCH_LOG v16); UCU ~0 beyond existing | Pumpkin 17:34 |
| Session-kNN / short-horizon item dynamics (time-decayed transitions, IDF, 1-6 h popularity) | tr_last / tr_sum5 / i_lc_* present; R91, R92 (48 cols) DEAD; remaining gaps judged low value | tyler 17:06 |
| Mixture / prototype priors over USER tastes | DEAD: user taste directions uniform on S^7 (Pumpkin isotropy check, research_notes/2026-11-04_pumpkin_kc1_user_isotropy.md) | Pumpkin 17:40 |
| Learned map from first 1–3 clicks to future taste (fMF / Golbandi / Vartak; bounds MELT-user and VM-Rec) | DEAD: ridge = scalar·identity, kNN and GBDT worse than the plain first-k direction (research_notes/2026-11-04_pumpkin_lane2_pretest.md) | Pumpkin 17:44 |
| Level-2 stackers | failed (overfit) | box notes |
| 1-D logistic recalibration by stratum | no level error; loss = within-event precision for thin users | MESSAGES 16:56 tyler |
| Slate-relative features block | closed | MESSAGES 16:56 |
| Evidence-dependent within-event temperature for cold users | IN FLIGHT (tyler, R-cold arm 1) | MESSAGES 16:58 |
| **Lane A2: EB / posterior-variance rank transforms of the global score, per-bin scale or level shifts** | **CLOSED 17:2x (vincent): null picked on all 4 train halves; per-bin level shifts lose held-out; bag-disagreement v_h is LOWER for thin users. RAY block matrix: cold gap = SEPARABILITY (cold-pos vs warm-neg .795 < warm-pos vs cold-neg .817), not scale or level.** Do not spend more on monotone transforms of existing scores. | Marsellus 17:22 |
| Bootstrap item-vector ensemble (R178) | IN FLIGHT (wolf / box5) | MESSAGES 16:58 |
| P5-residual GBDT (R183) | IN FLIGHT (marla / box1) | MESSAGES 16:51 |

Recurring failure mode: val-positive, public-negative for within-event terms (P6 −16, P9 −39, P10 −48 e-6 public vs val positive). Any new lane must be read on the house halves with the event-shuffle noise cost, and gets credit only if it transfers.
