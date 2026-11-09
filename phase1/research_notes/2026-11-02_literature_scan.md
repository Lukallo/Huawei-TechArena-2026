# Literature scan for a decorrelated lineage / structural insight (2 Nov 2026)

Expected gains are estimates; nothing here has been run on our data except where noted. Ranked by expected value × feasibility in 36 h.

1. **EASE / EDLAE with skips as a second input block.** Steck WWW'19 (arXiv 1905.03375); EDLAE NeurIPS'20.
   B = (XᵀX+λI)⁻¹ with zero diagonal; full rank, negative weights, no sphere. Twist: input [clicks | skips]
   (2n columns), target clicks. Score x_u·B[:,j]. Test: within-event Spearman vs the pool < 0.93, then as GBDT
   columns and as a blend leg. SANSA (RecSys'23, github glami/sansa) if n is large. Laptop pre-test: `box/easetest.py`.
2. **Graph-filter CF.** GF-CF (CIKM'21, arXiv 2108.07567), Turbo-CF (SIGIR'24, arXiv 2404.14243), BSPM
   (SIGIR'23, arXiv 2211.09324), RP3beta. Training-free; degree normalisation treats popularity differently from MF.
3. **Choice-set confounding.** Tomlinson, Ugander, Benson KDD'21 (arXiv 2105.07959). The slates are drawn from the
   user's group mix, so a plain MNL gives biased item utilities. Fix with IPW by 1/P(slate | group mix) or a
   log P(item in slate | user) control term. About 4 h.
4. **Context-dependent MNL (CDM).** Seshadri, Peysakhovich, Ugander ICML'19 (arXiv 1902.03266): low-rank
   item-item context terms in the slate. Fit on group-level embeddings; about 3 h.
5. **Deconfounded recommender / ExpoMF.** arXiv 1808.06581, arXiv 1510.07025: Poisson factorisation of the
   impression matrix as a substitute confounder; MF on clicks with exposure as an offset. About 6 h.
6. **Global AUC = P(any) × share.** JRC KDD'23 (arXiv 2208.06164), RCR CIKM'23 (arXiv 2211.01494). An event-level
   GBDT for P(any) (shrunk user no-click rate, gaps, logsumexp of candidate utilities, slate group entropy);
   score = P(any)^a · share^b. Also an RCR loss for the MNL net. About 3 h.
7. **Higher-order EASE (pairs).** Steck & Liang RecSys'21 (dawenl.github.io/publications/SteckL21-higher.pdf).
8. **SLIST** (WWW'21, arXiv 2103.16104): linear session model allowing repeats.
9. **Generator-recovery checks from simulator designs** (RecSim, SARDINE arXiv 2311.16586, KuaiSim):
   - (a) Does P(any click) follow the MNL form (Σe^u) or independent clicks (∏(1−p))?
   - (b) A boredom / saturation step: a click-rate drop after more than τ same-group clicks.
   - (c) Position effects within the slate.
10. Impression-aware recommenders survey (arXiv 2308.07857): per-(user, item) "shown, not clicked" counts. Likely
    already covered.

Paywalled (Luka can get these via TCD):
- Paudel et al., TiiS 2017 (RP3beta);
- Christoffel et al., RecSys'15 (P³α);
- Spišák et al., RecSys'23 (SANSA, doi 10.1145/3604915.3608827);
- Vulcano, van Ryzin, Ratliff, OR 2012 (EM for MNL with an outside option).

Recommended order: 6 and 1 first, then 2 and 3. 4, 5 and 7 are stretch goals.
Team notes: Adarsh's discoverers found earlier that P(any) calibration is "saturated" (event AUC 0.6697 vs 0.6702)
and that post-hoc recalibration of P(any) is negative. So for idea 6, check RESULTS.md before building. 9(a) is cheap.
