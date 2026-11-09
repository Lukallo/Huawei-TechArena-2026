> **Superseded (18:49): R82 is DEAD.** Val / eval rows are each user's FIRST event after the cutoff, so their histories have no
> post-cut clicks by construction; only later training-target events do, and cutting those changes nothing (box1: 0.81237 vs 0.81238).
> The table below stays as a map of which inputs read the event's own history.

# R82 rebuild map: which combo13s inputs read the scored event's OWN history, and whether they cut it at the block cutoff (osprey, 3 Nov 18:4x)

Context (box1, Marsellus 18:26): eval.npz histories end at C7 (no history click after the cutoff), while training / val events'
histories run up to the event (24 % of their history clicks are after the block cutoff). A feature that reads the scored event's
own history without cutting it at the block cutoff is trained and validated on fresher histories than eval has.

Two different uses of history, which this audit keeps apart:
* **click log** = history entries pooled into a user x item click table, filtered `h_ts < c` (used for taste vectors, CTRs, counts):
  never post-cut, no change needed;
* **own history** = the scored event's own <= 20 history items as row features (h_len, sph_hist, in_hist_*, is_last_clicked,
  tr_*, h_since_last_h, h_n_1d, svd_last_cos, mf hist tower input, the nets' history tokens): THIS is the mismatch.

| Input block | Reads own history? | Cut at block cutoff today? | File / switch to patch | Rebuild cost |
|---|---|---|---|---|
| pipeline.py cache (every K lineage: K24 / K20 / K16 / K12 / K14 / R18g / R25 caches) | **yes**: `padded_hist` at l.195 (h_len, sph_hist / ft_hist / svd_*, in_hist_*, is_last_clicked, tr_*, h_since_last_h, h_n_1d, h_span_h, h_uniq_ratio, h_pop_mean, h_same_tb_frac) and l.747 (mf / hist-tower scoring) | **no** (fixed by `HIST_CUT=1`, committed, default off; eval untouched) | pipeline.py `HIST_CUT=1` | full val + final cache per lineage (~15 min val / ~60 min final each on box6; several lineages per box) |
| pipeline.py FT / MF training (`_ALLH`, l.668 / l.708) | own histories of TRAINING events < c, as model inputs | n/a: those events are before c, so their histories are too | none | none |
| family.py (all GBDT families) Q11 / Q23 exposure + backbone | click log only (`_hts` with the < c filter in q23 / exposure) | yes | none (inherits the cache's own-history cols) | re-run families on the rebuilt cache |
| G6 / G5 (box3_g5.py, box3_g5_extra.py) | click log only (`hk = ht < cut`) | yes | none | none |
| expo / Q23 (r5b_expo.py) | no history (impressions < c + own slate) | n/a | none | none |
| J40d rare-item cols (box5_j40d_cols.py) | own history for `ease` = sum over the scored event's history items **with h_ts < c** | **yes, already cut** | none | none |
| magpie L1 / L11 cols (mg_l11_cols.py, mg_l1_sals.py) | own history for fold-in / history cols | **yes, HCUT=1** ("own history with h_ts < c_d") | none | none |
| magpie L14 b0 (mg_head.py) | own history | **yes, HCUT=1** (set explicitly; LEAKTEST randomises post-cut history) | none | none |
| L28 expoB (mg_l28_expoB.py) | own history of the user's first target event, h_ts < T0 only | **yes** (entries >= c never read) | none | none |
| J26 / J23 / MNL nets (r5b_slatenet_expo.py via box3_mnlx.py, features-only path) | `padded(D)` builds history tokens, but the features-only path **ignores** them | n/a for the shipped nets | none for the nets themselves | **inherit**: rebuilt cache X + re-train (val ~10 min, final ~60 min per seed) |
| R73f (osprey_r73.py) | **yes**: attention pooling over `padded(D)` history | **no** | add a cut in `padded` (h_ts < block cutoff) for D is T | small; not in combo13s |
| mg_l1b / l15 heads (l15_l1xm, l15_l14xm, box2_l15_l14hg6) | L1 / L14 cols cut (HCUT=1) **+ the pipeline cache cols, NOT cut** | partly | inherit from the rebuilt pipeline cache | re-run the heads on the rebuilt cache |
| rg / Russ-YANG frames (rggen, rgxg6, rglgb, box1's rg4 frames via r7_rg_lgbx.py / rgg6_frames.py, Adarsh's gen_features) | unknown here: the frame code is on box1 / Adarsh's repo, not box6 | **box1 to check**: if gen_features cuts histories at the frame cutoff, that's a candidate explanation for rgxe / rgxg6's strong board carry (Marsellus's note) | box1 | box1 |
| r6_rg pool members (tsfx24g / 20g / 16g / tsfxw14g, mnlx_tsf_k16 / k20, mnlx_warm_k12) | tsf* = pipeline-lineage family heads / MNL nets on pipeline caches, so **own-history cols uncut** (by construction of the cache); built by Adarsh, only their npz is local | no (inferred) | rebuild needs Adarsh's lineage dirs, or substitute our own K-lineage members | highest; consider replacing these pool members with our rebuilt equivalents |

## Reading
* The mismatch lives in exactly ONE place for our own members: pipeline.py's own-history features (l.195 / l.747). Everything magpie
  built (L1, L11, L14, L28) and J40d already cut at the block cutoff; G6 / expo / family exposure read only the < c click log.
* So the rebuild is: every pipeline.py lineage cache with `HIST_CUT=1` (val + final) -> re-run the families / nets / heads on top.
  The ~6 r6_rg pool members built on Adarsh's caches can't be rebuilt from here; if the test pays, swap them for rebuilt equivalents
  of ours.
* Expected sign: members that lean hardest on own-history features (is_last_clicked / in_hist / tr_last / h_since_last_h, the GBDT
  families) gain most on eval; magpie heads, which are already cut, may be part of why they carried well.
