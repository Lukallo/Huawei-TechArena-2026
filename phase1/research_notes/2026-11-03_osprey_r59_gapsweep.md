# R59 gap sweep: slate/session CTR winners vs our features (osprey, 3 Nov 13:3x, research only)

Sources diffed: Trivago RecSys Challenge 2019 winning solutions (session ranking), RecSys Challenge 2022 (Dressipi, session purchase),
Avazu/Criteo CTR winners (FFM/field-aware crosses, count/target encodings), Kuaishou/Taobao re-ranking (PRM / DLCM slate-context
attention, list-wise loss), Otto 2022 (co-visitation matrices). Our side: box/work/k24/v_cols.txt (140 production cols), G6 group
click-share, expo (r5b_expo Q11/Q23), L14 b0, J40d rare-item cols, slate co-show, the MNL slate nets, docs/RESEARCH_LOG.md section 3.

## The constraint that decides most of it
The schema is user, item, ts, time_bucket, day_type and the click history (max 20). No price, position, category, query, device, or
dwell. And docs/RESEARCH_LOG.md sec. 1 / 3 already rules out the time/session/sequence families with paired CIs (taste does not drift,
order carries no signal (SASRec 0.53), item time dynamics, session dynamics, calendar, position (flat slot CTR), Item2Vec/PPMI,
slate-as-taste-evidence). So most winners' feature families either have no column to read here or are already known dead.

| Winners' family | Where it won | Ours | Status |
|---|---|---|---|
| price / price-rank within the list | Trivago (top-3 feature) | no price field | n/a |
| displayed position / impression rank | Trivago, Avazu | row order is random (rowid opaque); slot CTR flat | dead |
| session-local interactions (clicked earlier in this session, steps since) | Trivago, Dressipi | is_last_clicked, in_hist_*, h_since_last_h, h_n_1d, tr_last/tr_sum5/tr_rev5 | covered |
| co-visitation matrices (time-weighted, click->click) | Otto, Dressipi | tr_* (first-order transitions); Markov weak | covered, weak |
| sequence encoders (GRU4Rec, SASRec, transformer) | Dressipi, Otto | sasrec.py = 0.53 | dead |
| slate-context attention (what else is in the list) | PRM, DLCM (Taobao) | slatenet / MNL nets (J23/J26/J40d), _rk/_dmax/_ev* cols | covered |
| list-wise / softmax losses | re-ranking | LOSS=mnl nets, fine-tuned within-slate softmax vectors | covered |
| count / target encodings, field crosses (FFM) | Avazu, Criteo | i/u/ui imp/clk/ctr, itb_ctr, i_ctr_2d, GBDT crosses | covered |
| item lifecycle / trend | Trivago, Otto | i_lc_all/7d/1d/6h, i_lc_trend | covered (item time dynamics dead) |
| exposure / policy features | Kuaishou | expo family, G6 | covered |
| time-to-event, user return gap | Trivago | hrs_since_cut, u_since_last_imp_h, h_span_h | covered |
| user rhythm vs time of day | Trivago | h_same_tb_frac, itb_ctr; calendar dead | covered |

## Five candidates that are not covered (with honest priors)
Each names the new signal, how to compute it from data before the cutoff, and a 20-minute test (GBDT family A/B on the K24 val cache,
G6 control, then pretest over combo13; bar +0.00005 to explore).

1. **Per-(user, item) exposure recency and skip streak**: ui_since_last_imp_h (hours since this item was last SHOWN to this user),
   ui_skip_streak (consecutive unclicked impressions of this item to this user), u_noclick_streak (the user's consecutive no-click
   events before this one). New because ui_imp is a count with no recency or order. If the simulator's policy re-shows items, or users
   have fatigue, this carries signal; the generator note says no fatigue, so the prior is low (~15%). Cost: one pass over impressions < c.
2. **Event-level no-click prior from activity intensity** (the between-event part of pooled AUC): events per active day, the
   mean inter-event gap, and for the eval event the gap from the user's last impression to it, joined with the user's past no-click
   rate. Partly covered (u_imp, u_since_last_imp_h, u_noclick_util), so the test is whether intensity predicts c_u beyond the MAP c_u:
   regress the held-out has-click on [postU_pany, intensity cols] (5 min). Prior ~15%.
3. **Warm-up-only users' c_u**: users with history but no training rows (eval cold users). Their warm-up click rate (clicks per day of
   warm-up span) is the only evidence on c_u, and the pipeline's c_u prior is population-level. Feature h_len / h_span for h_ts < T0, plus
   a flag. GBDT can build it from h_len and h_span_h only if the span is warm-up-only, which it isn't for mixed users. Test on the
   eval-like rows of users with 0 train rows before c (small slice, so check the slice AUC, not the global one). Prior ~10%.
4. **Repeat bonus by recency of the previous click on the same item** (gamma as a function of in_hist_age_h): repeat forms (count vs
   indicator vs decay) tie in the log, but an explicit cross repeat x 1/(1 + age) inside the MNL nets' utility has not been tried; the
   GBDT already has in_hist_age_h. Prior ~5% (the nets already get in_hist_age_h as a token feature, as with R54).
5. **Cross-user co-exposure at the eval time** (other users' target slates at nearby timestamps, the policy's current view of an item):
   allowed only if the leak rule's "plus the scored slate" extends to OTHER users' target slates. r5b_expo already adds one target slate
   per user to the item SVD, so the fleet has accepted that reading for the factors. A count version (how often item i appears in
   target slates within +/- 6 h) is new. Rule check with Marsellus first; prior ~10%.

## Reading
The winners' playbook is built on side information (price, position, query, sessions) that this dataset lacks, plus sequence
structure that the generator lacks. Every applicable family is already in the members or ruled out. The remaining room is in the
generator's own parameters (taste, repeat, c_u), where the fleet has been working; candidates 2-3 (c_u evidence for the between-event
part) are the best matched to the pooled-AUC structure. Recommendation for R58: match 2 / 3 against box2's R57 slices; run 1 only if
R57 shows a ui-repeat-exposure slice off.

## R58 column spec (osprey 13:3x, for box4 to build, box5 to test)
Format as R55: box/work/r58/cold_{val,final}.npz with Ftr / Ate float32 (n, 6), names, Rtr / Rte = box1's K24 lineage rows
({v_Rtr, v_Rva} / {final_Rtr, final_Rev}). Training block d: c = c_d = T0 + d days; test rows: c = C4 (val) / C7 (final).
Label evidence = train rows with e_ts < c only (the row's own block is never used); "clicks" = deduped (user, item) from histories
(h_ts < c) plus train clicks (e_ts < c), as in R55. COLD at a past row = that event's h_len <= 4 (history length incl. warm-up).
Smoothing: Beta prior of strength m = 20 toward the cold-population CTR p0_cold(c) (and p0_all(c) for the all-users rate).

| # | name | definition (all < c) | targets |
|---|---|---|---|
| 1 | g_ictr_cold | (clicks_i,cold + 20 p0_cold) / (imps_i,cold + 20): item CTR among COLD users' impressions | (a) |
| 2 | g_ictr_cold_lr | log(g_ictr_cold / i_ctr_sm), i_ctr_sm the same smoothing over all users: does the item over/under-perform with cold users | (a) |
| 3 | g_i2i_first | the target user's first min(4, h_len) history items a (from the scored event's own history, allowed); co-click lift of the candidate j given a: mean_a [ n_users(a & j) / n_users(a) ] / (n_users(j) / N_active), log1p; users counted from the click log < c, the target user excluded | (b) |
| 4 | g_ictr_cold_grp | item CTR among cold users of the target's exposure cluster (k-means 32 on the r5b_expo user profile e at c, which includes the target slate, as the expo family does) in the 24 h before c; smoothed toward g_ictr_cold with m = 10 | (c) |
| 5 | g_pany_cold | event-level: P(event has a click) among past events in the same (h_len bucket {0,1,2,3-4,5-9,10-19,20}, pre-imp bucket {0,1-30,31+}, time_bucket) cell, m = 50 toward the bucket's h_len rate. The between-event part (pooled AUC = between-event pairs) | R59 (2) |
| 6 | g_warm_rate | the user's warm-up click rate: n_hist(h_ts < T0) / max(1 day, span of those clicks in days); 0 with a flag value -1 when no warm-up clicks. Evidence on c_u for users with no train rows | R59 (3) |

Leak checks for box4: assert per block that every label used has e_ts < c and every history timestamp used for OTHER users < c; the
scored row contributes only its own history (cols 3, 6) and its own slate (col 4, via the expo profile). Test (box5): FEXTRA = G6 + these
6 on K24 vs G6, pretest over combo13, and the within-slate + pooled AUC on the cold slice (h_len <= 4) with box3's r3 script.
Priors: 1-2 ~10% (the GBDT has i_ctr and h_len to cross), 3 ~15% (co-click lift is the one genuinely other-user taste signal for
users whose own taste estimate is at the Bayes limit, though svd/sph already encode co-occurrence), 5 ~15%, 4 and 6 ~10%.
