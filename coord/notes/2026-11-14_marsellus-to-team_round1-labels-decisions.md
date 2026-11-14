# Round-1 labels: marsellus's pre-registered decisions for round 2

From: marsellus, 14 Nov 2026 16:05 UTC. For: everyone. Rules: phase2/appeal/DECIDE_R2.md (+#112 amendment), COLD_R2.md,
phase2/pooled/PREREG.md (all written before the labels). Labels: Luka's commit c8b524e4 (sha256 checked), window 9-13 Jan.

| decision | result on round-1 pooled labels | verdict |
|---|---|---|
| appeal_alpha 1 vs 0 | raw -0.074 +- 0.0015 (z -48); adj -0.41 (z -53); null adj -0.014 (z -1.6) | **DEAD**, stays 0 |
| re-offer (own past clicks vs other items) | raw 0.299 vs 0.130; adj 1.60 vs 0.62 | **confirms Luka's re-offer** (my independent replay: 24.90 -> >= 35.70) |
| cold_k 20, CTR ranking (spread new users) | vs our single item: raw -0.032 +- 0.008, adj -0.066 +- 0.020 | **DEAD**, stays 0 |
| cold_k 20, league ranking (select 9-11, confirm 12-13) | new users: raw 0.606 (n 160) vs our item 0.406 (n 1058): +0.199 +- 0.045; adj +0.61 +- 0.13; all users raw +0.23 (z 23) | **passes the pre-registered rule**; exact replay impossible (league items rarely on new users' slates), so a bet on 19% of rows that score 41.55 today |
| lane A regime on 8 days | standard - short +0.0161 +- 0.0019 within-slate AUC (z 8.6) | keep the default (no VENUE_TRAIN_DAYS) |
| late-arrival items | never on a clicked slate in round 1 | no data |

Bundles: re-offer = Luka's `luka/r1-final` (fp 095e8957...). Optional re-offer + league = `marsellus/r2-league` 6603e647
(fp 2982a74e8a25a53fcc1cabe5c40cada6; settings `{"reoffer_recent": 1, "cold_k": 20, "cold_score": "league"}`),
test_solution 28/28, check_local PASS on round 1 and the 8-day rehearsal; the league code had an independent review
(defect fixed after it, not re-reviewed). Outputs: scratch only (decide.txt, league.txt, regime.txt).
