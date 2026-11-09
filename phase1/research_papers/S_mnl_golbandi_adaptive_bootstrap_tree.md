# Adaptive Bootstrapping of Recommender Systems Using Decision Trees

- **Authors / venue / year:** Nadav Golbandi, Yehuda Koren, Ronny Lempel / WSDM 2011 (doi 10.1145/1935826.1935910)
- **URL:** https://doi.org/10.1145/1935826.1935910 (ACM 403 from this IP; metadata + 18 references confirmed via Crossref; method from the paper as known to the author, not re-read today)
- **Found via:** simulator-inversion thread (ML / bandit / causal), level 1 (seed list item 4; companion of Zhou et al. fMF)
- **Topic lane:** 1 cold-start

## 3-line takeaway
1. Builds a ternary decision tree over items for the new-user interview: each node asks one item; children = liked / disliked / unknown; every node stores the *bias-corrected mean rating profile* of the training users routed to it, and a new user is predicted by the profile of the node they reach.
2. Node-item selection is exact and cheap: for each candidate item the split error is Σ_children Σ_{users, items} (r_ui − mean_child(i))² computed from sufficient statistics (per-child Σr and Σr² per item), so the whole Netflix tree is grown in minutes; a "unknown" branch is mandatory because most users have not seen most items — the direct analogue of "no event in that exposure group".
3. Reported RMSE on Netflix drops monotonically with tree depth 1→6 questions, the first 1–2 answers giving the largest gain and the curve flattening after ~5 — the only published cold-start *learning curve vs number of answers* among the interview papers.

## Relevance to our problem
Same idea as fMF but non-parametric: the predicted profile for a thin user is the pooled behaviour of warm users with the same first answers. For us the "answers" are observed, not asked: the exposure group of the 1st (2nd, 3rd) clicked item, whether the user's early events had no click, and the count of events. The paper's learning curve (gain concentrated in the first 1–2 answers) matches the house finding that the loss is in 1–4-click users: one or two clicks already identify the leaf, so a learned pooled profile can be much sharper than a global prior shrunk with pseudo-count 2. The sufficient-statistics trick means the pre-test is trivial: group warm users by (expo-group of 1st click, expo-group of 2nd click), compute each group's future K20 click-share, and check whether it differs from the global share (χ² per cell) and from what the vMF posterior implies.

## Testable in ≤3 h on GBDT + posterior-taste features?
**yes.** Recipe (the 30-minute pre-test for the fMF lane): (1) warm users with ≥5 pre-cutoff clicks; key = (K20 group of click 1, K20 group of click 2); value = share vector of clicks 3…n over K20; (2) compare, per key, the mean future share to the global share — report the fraction of keys with χ² p<0.01 and the Jensen–Shannon gain over the pseudo-count-2 G6 prior; (3) if gain > 0.01 nats, use the leaf shares as a *prior* for G6 of 1–2-click users (replace the global prior in G6's pseudo-count-2 shrinkage with the leaf share) and gate on half A / half B, cold slice + global. This is the simplest possible version of the taste-regression lane and needs no new model.

## Expected effect on global AUC and risk
+0.00003 to +0.00015 global (thin-row G6 columns go from near-constant to informative). Risk: low (feature-only, cross-event); may be zero if the first click's exposure group is already in the taste posterior's reach (R65 weak coupling). Overlaps with the fMF lane (same idea), not with any in-flight job.
