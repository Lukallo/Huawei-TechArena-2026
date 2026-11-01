# Fable round 1: where a +0.002 board step can still come from (1 Nov 2026)

**Best bet, in two sentences.** The 29–30 Oct jumps are best explained by teams rank-blending each other's prediction
files (nine teams converged on 0.8320–0.8331 regardless of where they started, which is the signature of a shared file,
not a shared method), and the only legitimate counterpart open to us is a *second and third model lineage built from the
two public competitor codebases* (Russ-YANG's WALS + choice-head stack, board 0.8275, source pushed 30 Oct 14:41 UTC;
ACTOR-ALCHEMIST's full V31 source, pushed 30 Oct 00:57 UTC), rebuilt on our VAL_DAY=4 split and added to the team greedy.
Our own calibrated blend-gain model (ratio 0.95 on 14 of our pairs, `RESULTS.md` Q0) puts that at +0.0010 to +0.0020 on
the board for a partner at 0.8275 with Spearman 0.96–0.97, plus +0.0003 to +0.0005 for the AA lineage; it is the only
path I found with quantitative support for ≥ +0.002, because everything inside our own generator model is at its
information limit (± 0.001).

Scope note: research only. Every number below comes from a read-only check run today unless it cites an existing doc.
Checks ran inline (numpy, < 2 GB, each under 5 min); inputs are named with each check so they can be re-run.

---

## 1. What I checked today, and what it closed

| Check | Result | Closes |
|---|---|---|
| Eval histories vs train: every in-window history click of every eval user is a train clicked row (363,009 of 363,009); same for train histories (398,460 of 398,460). Warm-up spans exactly 14 days. No eval history timestamp ≥ cutoff (max is 1 min before) | **No hidden events, no post-cutoff clicks** | "the eval file holds unseen clicks" |
| ID hashes (first 3M rows of `TechArena-fresh/train.csv`): CTR by hex nibble at each of the 32 positions of `rowid`, `event_id`, `item_id`, `user_id`: max \|z\| 2.8 / 1.7 / 3.4 / 3.5 (null for the max of 16 normals ≈ 2.5); numeric hash value AUC 0.5013 / 0.4991 / 0.4999 / 0.5001; LightGBM on rowid nibbles, held-out 0.498 | **No label in the hashes** | the one leak nine teams could have shared in 36 h |
| Time-bucket / weekday taste: within-user click-pair cosine on the 8-sphere vectors, pairs on different days, 44k users: same bucket 0.2974 vs other bucket 0.2977 (SE 0.0003); same day-type 0.2991 vs other 0.2957 | **No context-dependent taste** (the 0.003 day-type gap is a hundredth of the pair SD and comes from the small weekend sample) | `time_bucket`, `day_type` as taste context |
| Churn vs clickiness: train users absent from eval (1,517) have the same train has-click as the stayers (0.626 vs 0.637 at 1–3 events, 0.624 vs 0.640 at 3–6) | **Activity and c_u are independent** | delay as an engagement signal for has-click |
| Skip weight in the Rocchio user (day-4 production sphere vectors, 30,154 clicked val events): α 0 / 0.4 / **0.8** / 1.2 / 2 / 4 → within-event 0.7939 / 0.7942 / **0.7944** / 0.7935 / 0.7909 / 0.7802 | **Skips are already weighted optimally.** Russ-YANG's "heavy negatives" WALS gain is relative to a clicks-only ALS, which we passed at v5 | skips-as-negatives as a new signal |
| Item appeal ∝ popularity: fresh val CTR by pre-cutoff impression decile 0.050 → 0.062; log-impressions alone within 0.550; smoothed item CTR alone 0.608; best addition to taste +0.0013 within (1.0 × CTR) | Weak term, already in the GBDT (`i_imp`, `i_ctr`, `itb_ctr`) | item bias as the missing utility term |
| Repeat rows (11,957 val rows, CTR 0.299): item replay-rate split-half corr 0.117 (label-shuffle null 0.040); within-repeat AUC: taste 0.647, `in_hist_cnt` 0.554, item replay rate 0.530; 2-fold GBDT with vs without the item replay columns 0.6302 → 0.6313 | +0.001 on 2.5 % of rows → ≤ +0.00005 global | item-level "replayability" |
| Full-log repeat bonus: candidates the user clicked before but which left the last-20 history: 0.03 % of val rows, CTR 0.236 (in-history 0.299, fresh 0.057) | Real, but on about 150 rows | `REFRAME.md` A6 |
| Eval delay distribution vs the day-4 forward-recurrence (`diag/r12_delay.out`): matched below 72 h; 9.4 % of eval rows have delay > 72 h and no validation counterpart | Not a selection effect, but an **unvalidated cohort** (H4) | |

Data facts used below: 54,456 users (53,003 in train, 52,939 in eval, overlap 97.3 %); eval delay median 16.9 h,
q90 70 h, max 168 h; train inter-event gap median 4.3 h; last-train-event → eval-event gap median 31.5 h; 2.5 % of eval
rows are in-history items; eval users with no train event 1,453 (mean history 2.4, 20 % empty).

---

## 2. Ranked hypotheses (expected board gain × probability)

### H1. Second and third model lineages from the public competitor codebases, into the team greedy

- **Mechanism.** The team blend's families agree at Spearman 0.968–0.998 and its last three additions carried only
  0.48× to the board. A lineage built on different estimators (weighted-least-squares factors with heavy skip
  confidences, an 11-way softmax MLP head over cached frames, a generative choice likelihood that uses warm-up clicks)
  is correlated with ours at about 0.96, which is where rank blending pays: the blend-gain model gives +0.0020 for a
  partner at parity and +0.0006 for one 0.003 below us (`RESULTS.md` Q0 table; model accuracy 0.95 on 14 of our pairs).
- **Evidence.**
  - https://github.com/Russ-YANG/hw_comp (branch `shiqiu`, pushed 2026-10-30 14:41 UTC). `EXPERIMENTS.md` logs
    **online 0.8190 (v5) → 0.8268 (v9) → 0.8275 (v10)**; their reweighted local metric tracks the board within 0.001.
    Pieces: `wals.py` (rank 9, skip confidence 600–1000 × log1p counts; clicks-only ALS 0.767 → WALS 0.808
    standalone; LightGBM 0.826 → 0.832 local), `choice_head.py` (softmax over 10 + no-click, rank-blend 0.7/0.3 with
    LightGBM, +0.0012), `gen_features.py` (generative likelihood with warm-up clicks, +0.0007 online), `add_event_aggs`
    (+0.0008). Their rejected list agrees with our dead list: SASRec/DIN, time features, WALS time decay, lambdarank,
    transductive eval counts (AUC 0.518–0.521), eval-mix sample weights, history-length calibration.
  - https://github.com/ACTOR-ALCHEMIST/tech-arena-phase1: second push 2026-10-30 00:57 UTC, "complete training
    source, configs, and historical snapshots" (1,812 files under `full_project/`). This removes the Q3 blocker ("the
    package can't run on other inputs"). V31 = 323-dim features (CF/ALS/SGNS 112, spectral 88, exposure-supervised
    MF 48, spherical 44, consensus 31) → MLP with a 10+no-click softmax. Our estimate of its board level stays
    0.8226–0.8250 (`RESULTS.md` Q0).
  - Our cross-lineage numbers: AA's eval file is Spearman 0.966 with ours and 89 % of the rank difference is within
    events; Luka's sf/lw families (our own feature lineage) got weight 0.12 and about +0.0005.
- **Why we miss it.** Every family in the pool shares the sphere-8 vectors, the vMF posterior and the exposure SVD. The
  greedy can only re-weight near-duplicates.
- **Expected gain.** Russ-YANG lineage: +0.0010 to +0.0020 (P ≈ 0.5 that it keeps ≥ +0.0010 after the greedy). AA
  lineage: +0.0003 to +0.0007 (P ≈ 0.6). Together: plausibly ≥ +0.002, P ≈ 0.35.
- **Cheapest test (half a day, CPU).** Clone `hw_comp`; run `features.py` → `wals.py` → `train_lgb.py` →
  `choice_head.py` → `blend.py` with their cutoff set to our day 4 (their `common.eval_mix_weights` frame is the same
  first-event-per-user split as ours); write the val predictions in `ovn_Rva` order; measure Spearman with
  `data/r6_b_va.npy`; run `r6_team_greedy.py VALONLY=1` with the new family. Pass: held-out ≥ +0.0005 on 4/4 folds. A
  diverse family's carry should be nearer 1× (as the exposure family's was) than the 0.48× of the last additions.
- **Leak status.** Their WALS, counters and `ui_noclick` use impressions before the cutoff only; the event aggregates
  are slate-internal; they dropped transductive eval counts themselves. AA's representation snapshots are fitted
  through Jan 26, so for AA only a full re-run at our cutoff counts (not their NPZs). Clean if rebuilt. **Never upload
  their CSVs** (standing instruction); blending our own rebuilds of public code was authorised on 30 Oct.

### H2. What the nine teams did: shared prediction files (explanation, not a lever)

- **Mechanism.** Rank-blending a file from a stronger team. With Spearman 0.96–0.97 between lineages, a 0.8275 team
  blending a 0.8320 file lands at ≈ 0.8326 (our model), a 0.8293 team at ≈ 0.8332, and a 0.8272 team with a worse
  weight near 0.830. That is the observed 0.8320–0.8331 band plus Triple T at 0.8304.
- **Evidence.** (i) Starting points 0.8275 (Cybots), 0.8293 (What?!), 0.8272 (Triple T), 0.8310 (TU Dublin) all end
  within 0.0011 of each other inside 36 h; independent method discoveries add to each team's own base and would keep
  the spread. (ii) Cybots went 39th (0.8189 on 27 Oct) → 0.8275 (28 Oct) → 0.8321 (30 Oct) → 0.8331 (1 Nov), +0.014 in
  four days, with four members and no public code. (iii) The registration/merger window closed 30 Oct (TU Dublin
  merged into SignalRank on 27 Oct); a merger moves the merged team's best score discontinuously. (iv) The SignalRank
  room transcript names uploads after other teams ("free_lunch_champ_90_10", "csdt_aligned_pure"); their scores
  (0.8216, 0.8148) show these were *not* blends with the real 0.833 files, so (iv) is weak either way. (v) The
  organisers said they police "teams collaborating to bypass the submission limit" (webinar ≈ 35:08). (vi) No public
  method, repo, post or FAQ change is dated 28–30 Oct (25 `gh` searches, 12 extended web searches).
- **Our number.** A partner at 0.8290 would take our 0.8291 to ≈ 0.8306 (Q0 table row "0.8290 → best w 0.58 →
  0.83038" from a 0.8276 base, slightly more from 0.8291): the top-15 line. I am not recommending it; it is the
  behaviour the organisers named, and the merger window is closed. It is here because the brief asked what the nine
  teams found, and this is the only account consistent with the convergence pattern and the empty public record.

### H3. The generator-exact joint fit at eval volume as one more family (Q25 + Q2, scripts ready)

- **Mechanism.** One MNL over the 10 candidates + outside option with the full fitted utility (β·taste on the
  8-sphere, a·log π_u(g)/p(g), b·e_u·(f_i − m_g), γ·repeat with recency, c_u), fitted jointly on all 7 days + warm-up
  pseudo-slates under the sphere prior, scored exactly. Twin v3 puts the exposure channel's remaining true-value
  headroom at +0.007, of which the reachable user-side share is about +0.003, and the true c_u at +0.003.
- **Evidence.** `QUEUE.md` round 6 ceilings; 5b T2 (exact user posterior +0.0026 global on the twin with ft vectors,
  "the +0.002 is c_u"); `r6b_q25_dump.py` / `r6b_q25_net.py` exist and are queued.
- **Why we miss it.** The backbone is `postU_pclick` (taste + c_u, no exposure); exposure enters only as GBDT columns
  and a net branch. No family scores the whole fitted generator.
- **Expected gain.** +0.0003 to +0.0008 held-out as a family, P ≈ 0.5. Not ≥ +0.002 alone; listed because it is cheap
  and its carry should be about 1× like the exposure term's.
- **Cheapest test.** Run Q25 as queued (val 2.5 GB), then `r6_team_greedy.py VALONLY=1`.
- **Leak status.** Clean (pre-cutoff impressions + own slate).

### H4. The 72 h+ delay cohort: 9.4 % of eval rows that no validation has ever scored

- **Mechanism.** Eval delays run to 168 h; VAL_DAY=4 stops at 72 h. Our within-event AUC falls 0.82 → 0.77 from delay 0
  to 48 h+, and the delay-dependent inputs (`hrs_since_cut`, `h_since_last_h`, `u_since_last_imp_h`; adversarial AUC
  0.71–0.75 between training and target rows) are extrapolated for about 5,000 eval events. A mis-set cross-event
  level there costs more than any within-event lever, and the r12 scaling test (`C4 delay≥48 ×0.9 / ×1.1: −0.0000 /
  −0.0000`) ran on a cohort the trees had seen.
- **Evidence.** `diag/r12_delay.out`: eval has 2,236 / 1,273 / 898 / 585 events at 72+ / 96+ / 120+ / 144+ h; the
  blend's mean P(any) there is 0.638–0.643 against 0.627 at 48–72 h in validation; `final_Xtr` has `hrs_since_cut` q99
  87.5 h, so rows beyond 120 h are learned from a few hundred training rows.
- **Why we miss it.** Validation design. Part of the 1.07× vs 0.48× carry puzzle may sit here.
- **Expected gain.** 0 to +0.0008 on the board if the level is off by the size of the 48+ vs 0–24 h gap; P(any gain)
  ≈ 0.3. Mainly a *risk check* before 4 Nov.
- **Cheapest test (2 h).** `VAL_DAY=2 K_SVD=14` run of the exposure bag (cutoff day 2, first events in days 2–7, delays
  to 120 h); fit the per-cohort intercepts `logit p' = α_c + a_c·logit(bag)` for delay 72–120 h, cross-fitted by event
  (the `r10_resid.py` frame). If α is non-zero at > 3 SE, apply the day-2 intercepts to the eval 72 h+ rows.
- **Leak status.** Clean.

### H5. Per-item utility scale (item "sharpness") in the structural scorer

- **Mechanism.** The sphere fit forces |v_i| = 1. If items have a length (a per-item β_i), polarising items get sharper
  responses. The GBDT cannot learn it (no item id); only a structural scorer with a shrunk per-item scale can.
- **Evidence.** `PARADIGM_SHIFT.md` I-scale: real split-half +0.24 / +0.34 (items with ≥ 4 / ≥ 8 clicks per fold) vs
  null +0.23 / +0.27: an excess of +0.07 on the better-measured items, the only item-side statistic in the repo above
  its null. "Forcing equal length beat estimated lengths" (`sphere_exp.py`) used unshrunk lengths from about 12 clicks
  per item, so it does not rule out a small true spread.
- **Why we miss it.** The sphere projection discards length by design (v10 was the biggest single gain because the
  *noisy* lengths hurt).
- **Expected gain.** If the true length CV is 0.1, about +0.001 within-event; P ≈ 0.25 that it clears +0.0003 global.
  Listed because it is the last untested item-side degree of freedom.
- **Cheapest test (1 h).** `sphere_fit.py` with a per-item log-scale parameter penalised toward 0 (λ 0.3 / 1 / 3),
  cross-fitted by user fold; within-AUC vs the production fit; split-half correlation of the fitted scales against a
  twin null.
- **Leak status.** Clean.

### H6. Small riders already measured (take them only with a rebuild)

Q34 seed-averaged taste vectors (+0.0004 twin global); Q36 warm pseudo-slates at weight 1 with an outside option
(Russ-YANG: warm weight 0 → 1 moved their generative model +0.009 standalone and +0.0007 online; our 5b T9 points the
same way); Q14 SGNS (+0.0001); Q32/Q33 (+0.0001); the AA eval-file rank blend at w 0.15–0.30 (+0.0004 to +0.0007 on
the board, authorised on 30 Oct, never uploaded). Sum ≈ +0.0008 held-out, ≈ +0.0004 on the board at 0.48×.

---

## 3. Answers to the brief's questions

- **First-event selection.** Nothing exotic: delays below 72 h match the day-4 forward-recurrence, has-click does not
  depend on activity or churn, and the eval slate is drawn from the same π_u(t) the user had before the cutoff. The
  effects are the mix (one event per user with 2× impressions; worth +0.011 of the +0.0137 offset) and the 72 h+ tail
  (H4).
- **Where AUC is lost.** Within-event shares (0.80 share-only vs 0.95 oracle). Under the twin that loss is estimation-
  limited on both sides (users count-limited; items +0.007 even with perfect users). Has-click is worth +0.008 at most
  even if perfect. No feature-level lever ≥ +0.002 survives: the repo's 40 queue items and today's eight checks agree.
- **What a designer built.** 20 agents (item groups) with a per-user attention share π_u that rises 13 % after a click
  and decays over 48 h; taste-blind within-group item choice; a replay mechanism on the visible last-20; an 11-way logit
  with a static per-user outside option. Everything measurable about it is already in production.
- **Label-free eval information.** Own slate (used), other users' eval slates (x_all, +0.0003), delay (used),
  histories (identical to train). Nothing else exists: hashes are random, timestamps are whole minutes, row order is
  shuffled.
- **Why 1.07× vs 0.48×.** The exposure term's value grows with impression volume (5b T24: +0.0059 at day 4 → +0.0067
  at day 6), so it carried ≥ 1×. The later families were picked by a held-out greedy over near-duplicates (selection on
  within-event reshuffles) and do not scale with volume. Expect H1's carry nearer 1× (different lineage) and H6's nearer
  0.5×.
- **What nine teams found in a day.** H2.

## 4. Order of work for the human and the next agent

1. H1, the Russ-YANG lineage on our split (today). 2. H1, the AA full-source rebuild at our cutoff (tomorrow). 3. H4 risk
check on VAL_DAY=2 before the final upload. 4. H3 as queued. 5. H5 only if 1–3 leave time. Pick the final file by
held-out validation, not by public score (public-minus-private SD of a two-file difference is 0.0013, `r5_split.py`).
