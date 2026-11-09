# SCOUT — public intel on Huawei TechArena Ireland 2026, Phase 1 (scouted 2026-11-02)

Public web only. Read READMEs and notes pages; no code or prediction files were downloaded, cloned or run.
Already-known repos were skipped (Russ-YANG/hw_comp, ACTOR-ALCHEMIST, jancastachova/techarena2026-atu,
Engr-Riaz, H1di, Ife-Ojo/Huawei_TUDers, ShushantaTUD, YASASHWI70, prjkt-avengers report).

## Bottom line
- None of the top-15 teams has published a write-up. Searches for Latent Space, NextToken, Cybots, CSDT, free lunch,
  Team Signal, P3 Labs, PROMETHEUS and the others plus "techarena" found nothing.
  No LinkedIn, Medium, Kaggle or Hugging Face posts were found for this task.
- The official site (techarena-ireland.hackathon.com) has only the timeline: Phase 1 runs Oct 21 to Nov 4, selection Nov 5-6,
  top 15 announced Nov 9, onsite Nov 14-15. The platform site is behind a login.
- Two new public sources have substance: **Ife-Ojo/Huawei-CTR-Shared-Baseline** and **DavidWorkGitHub/Hackathn-Transcrpt** (team SignalRank).

## Sources

### 1. Ife-Ojo/Huawei-CTR-Shared-Baseline
- URL: https://github.com/Ife-Ojo/Huawei-CTR-Shared-Baseline
- Team: probably "Huawei TUDers", the same owner as Huawei_TUDers. The board shows them at 0.806291.
- Date: about late October 2026. Only 3 commits and none are dated. Its validation folds use Jan 25 and Jan 26 cutoffs.
- Claimed public LB: 0.810459 ("Phase 15C"). Local: fold A 0.8175, fold B 0.7998, pooled 0.8141.
- Techniques claimed:
  - 98 candidate features. Core GBDT blend: LGB 45%, XGB 30%, CatBoost 25% (p_core).
  - **Specialist router.** A separate LGB for short-history users is mixed in as 0.7·p_core + 0.3·specialist,
    routed on `u_history_length`.
  - **"Method C event calibration".** A 36-feature event-context classifier with gamma=0.40. The formula is not given;
    it is probably a power or tempering adjustment of row scores by an event-level probability.
  - **Event factorisation.** q_event = P(at least one click in slate), from a 50-feature LGB:
    36 context features plus 14 "collaborative SVD geometry" features.
    p_choice = categorical softmax over the 10 candidates. p_cond = q_event × p_choice.
    The final score is a 50/50 blend with the base prediction.
  - **Bilinear Procrustes metric SVD.** SVD k=64 snapshots per day (Jan 26 and Jan 27) are aligned with Procrustes,
    and a bilinear metric is learned on top (`refined_svd.py`). The geometry features feed the event model.
- Takeaway: the score is low, so this is not a team to copy. The structure is interesting:
  an explicit event-level any-click model multiplied by within-slate share, plus cross-day SVD alignment.

### 2. DavidWorkGitHub/Hackathn-Transcrpt (team "SignalRank", US entry)
- URLs: https://github.com/DavidWorkGitHub/Hackathn-Transcrpt ,
  .../blob/main/docs/PROJECT_NOTES.md , .../blob/main/room/TRANSCRIPT.md ,
  .../blob/main/source/03-official-faq.md , .../blob/main/source/07-platform-chats-and-webinar-qna.md
- Date: context pack from 27 Oct 2026. One commit, undated.
- Score: best public 0.825657 (24th of 50 on 27 Oct).
- Leaderboard snapshot quoted (27 Oct): **free lunch 0.832966 (1st), CSDT 0.832692**, Team Signal 0.829602,
  cut line 15th MUnemployed 0.827904, Latent Space 0.822162, Huawei TUDers 0.806291.
  For reference, our board score is 0.832010.
- Data facts from their notes:
  - **Eval users return later than the validation folds: median gap 42.6h, p90 70h.**
    Adversarial AUC between validation and eval is 0.61 (fold A) and 0.67 (fold B).
    Window-identifying features are flagged as shift risks and excluded.
  - Click-event rate is about 62.9% in train and 63.3-63.4% in validation.
    They refuted a no-click mismatch as the cause of the local-to-public gap.
  - Histories hold clicks only (last 20, oldest to newest), with warm-up clicks before Jan 20.
    Some eval users are new or have empty histories.
  - The public/private split is random by row, and the final ranking uses all rows.
- Techniques:
  - Recency, slate and cold-start feature block (58 `rec_` columns).
    It added about +0.001 on GBDT v1 and nothing on v2.
  - Max cosine similarity of the candidate to the history is their best sequence column (0.546 alone).
  - SASRec-lite is useless alone (0.515).
  - Softmax choice model over 10 candidates plus no-click, with user/item factors and history pooling.
    It is trained only on days before the scored day, with weight decay 0.7. Alone it scores fold A 0.742.
  - GBDT v2 scores fold A 0.772 and fold B 0.789.
    Stacking choice outputs (logit, share rank, P(any click)) into GBDT scored lower (0.761) than GBDT v2 alone.
  - Blend weight tweaks moved the score by about 5e-5, which they treat as noise.
- Organiser hints: the starter is smoothed item/user CTR in log-odds (pseudo-count 50) plus co-click cosine (weight 25).
  The webinar reading list was SASRec, TIGER, HSTU and Schnabel 2016 (propensity / exposure bias).
  The webinar said "a logged click reflects both preference and exposure". Phase 2 is not a CSV submission.
  Ideas the webinar suggested: time since the user's last click, time since the item was last clicked by anyone,
  candidate repeats and positions in the history, within-slate rank of a score, and `time_bucket` × `day_type`.

### 3. abraham0-alt/Huawei_test-run
- URL: https://github.com/abraham0-alt/Huawei_test-run
- Team: unknown. Date: Oct 2026. No scores; the results log is empty.
- Techniques: 5 time-ordered event folds, label aggregates fit only on the fit partition, and an item-CTR baseline.
  The models are probably LGB or CatBoost (inferred from .gitignore). Nothing new.

### Irrelevant or dead
- Mai1333/Huawei-Tech-Arena-2026-Hackathon returns 404.
- Druid-0/TechArena_2026_HACKATON has no README; its folders "1/tt-challenge", "2" and "3" look like a different challenge.
- LiXiaoquanSU/huawei_projet_2026 is Huawei France (WiFi CSI).
- sy-afk/HUAWEI_2026 and wcnjing/huawei-2026 are Tech4City (scam app).
- siliconrepublic.com has an article on the 2026 event with no technical content.

## Ranked leads that look NEW relative to our stack
(Our stack: GBDT, choice models with sphere taste vectors, exposure/sampler SVD, signed-ALS, WALS Russ-YANG rebuild,
group click-share features, Caruana rank blends.)

1. **Return-gap shift correction.** The eval rows are each user's first event after Jan 27, and those users come back
   much later than in our folds (median 42.6h, p90 70h). Adversarial AUC is 0.61-0.67.
   - Build features that are relative to the gap: time since the last click divided by the user's typical
     inter-event gap, and decay of the user's taste over the gap.
   - Re-weight or subsample validation events so their return-gap distribution matches eval.
   - Audit features that encode the absolute window.
   - Cheap to test, and it may explain some of our val-to-LB gap.
2. **Separate event-level any-click model × within-slate share.** About 37% of events have no click, so global AUC
   depends heavily on the event-level level of each slate.
   - A dedicated GBDT on event-context features (return gap, history length, time bucket, user click-rate, slate
     popularity dispersion, top-1 choice margin) gives q_event. Multiply it by the MNL share and blend in logit space.
   - Our MNL's no-click outside option gives this only implicitly.
   - Ife-Ojo also uses gamma-tempered event calibration (gamma 0.4), i.e. score · q_event^gamma; sweep gamma.
3. **Short-history specialist.** Train a separate GBDT on users with ≤k history clicks (and cold or new users),
   then mix or route by `u_history_length`. Our global model may under-serve the empty-history eval users.
4. **Cross-day aligned SVD (Procrustes).** Fit a factorisation per daily snapshot, align it to the previous one with
   orthogonal Procrustes, and use drift features such as item vector movement and user–item cosine in aligned space.
   - This differs from our single-fit sampler SVD. Lower prior: it is a weak team's idea.
5. **Webinar-hinted cheap features.** Time since the item was last clicked by anyone (global item recency at event
   time), candidate position in the user's history, and `time_bucket` × `day_type` interactions.
   Check whether these are already covered.

Not new or negative: SASRec-style sequence models (SignalRank 0.515 alone; the starter docstring pushes MF instead),
stacking choice outputs into GBDT (it hurt SignalRank, but their GBDT was weak), and blend-weight micro-tuning (noise).

## Scout verdict (coordinator, 2 Nov)
All three leads and the webinar hints are already measured null in our stack: return-gap shift (has-click flat in delay; eval-mix weights -0.0004; delay-matched targets 0), P(any) x share (B2 STOP, Q41 -0.0002..-0.002), short-history router (Q48 dead; feinmaster owns cohorts), item recency / history position / calendar (box4 no drift; repeat features in production; NOCAL). No top-15 team has published anything.
