# Public-dataset job for muthur (offline design study; nothing trained here ships)

Rules check first: `coord/notes/2026-11-09_marsellus-to-team_outside-data-rules.md` (verdict: **unaddressed**; offline
design use only, nothing fitted on these data goes to the venue). Code: `phase2/data/adapters.py` (branch
`marsellus/datasets`), tests `python phase2/data/test_adapters.py` (113 checks; 75 s alone on a 4-core box, 6 min when sharing it).

**Why:** every result so far is on our own generator. These runs ask: on real logs of different shapes, does any
rung collapse (lane A GBDT vs raw taste vs popularity; SASRec vs popularity / recent), and which market policy is
robust when the world's tastes come from real data?

## 1. Datasets (licence and size checked 9 Nov 2026 from the official pages/APIs; nothing downloaded)

| Dataset | Official URL (file to fetch) | Licence (quote) | Compressed size | Fields: typed events / exposure / time |
|---|---|---|---|---|
| **Last.fm-1K** (music plays) | https://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-1K.tar.gz (page: ocelma.net/MusicRecommendationDataset/lastfm-1K.html) | "distributed with permission of Last.fm. The data is made available for non-commercial use." Must reference the Last.fm webpage. | **672,741,554 B** (HTTP Content-Length); inner tsv md5 `64747b21563e3d2aa95751e0ddc46b68` (README) | 19,150,868 scrobbles, 992 users; user, ISO timestamp (s), artist/track MBID + names. Plays only: **no skips, no exposure**. Skips inferred (gap to next scrobble < 60 s). |
| **MovieLens-1M** | https://files.grouplens.org/datasets/movielens/ml-1m.zip (md5 file: `ml-1m.zip.md5` next to it) | "may be used for any research purposes under the following conditions: … may not redistribute the data without separate permission … may not use this information for any commercial or revenue-bearing purposes without first obtaining permission" (ml-1m README) | **"6 MB"** (grouplens page); md5: read `ml-1m.zip.md5` (our proxy could not fetch it: grouplens' TLS chain fails here) | 1,000,209 ratings 1–5, 6,040 users, unix seconds; no exposure; ratings ≥ 4 = positive, ≤ 3 = typed negative. Bursty time (compressed). |
| **KuaiRand-Pure** (random exposure) | https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz (optional bigger: `KuaiRand-1K.tar.gz`) | GitHub/kuairand.com: **CC BY-SA 4.0** (LICENSE file "Attribution-ShareAlike 4.0 International"); the Zenodo record metadata says `cc-by-4.0` | Pure **47,432,272 B**, md5 `0820331067a3784d9691136f772b35a7`; 1K **1,135,436,720 B**, md5 `6b0b9c8222d67fcd4c676218edca3f1f` (Zenodo API) | **every row is an exposure** (impression) with is_click, is_like, is_hate, long_view, play_time_ms, duration_ms, time_ms; **is_rand = randomly exposed item** (uniform-exposure slice: IPS tests); 4/08–5/08 2022. |
| **Yambda-50M** (music, typed) | https://huggingface.co/datasets/yandex/yambda/resolve/main/flat/50m/multi_event.parquet | HF card + LICENSE: **Apache-2.0**; card also says "published exclusively for scientific and research purposes" | **384,465,869 B**, sha256 `b92f6c97277a554c8a7d6cfea900eca51639fd53a3e6c4fa58b82e35fd35804d` (HF LFS oid) | 10,000 users, 934,057 tracks, 46.5 M listens + 0.88 M likes + 0.11 M dislikes (+ unlike/undislike); **listen with played_ratio_pct and track length → play / skip / replay**; **is_organic (0 = recommendation-driven exposure)**; timestamp in 5-s bins, anonymised origin. |
| **RetailRocket** | https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset (`events.csv` only) | **CC BY-NC-SA 4.0** (Kaggle API metadata) | events.csv **94,237,913 B** uncompressed (whole dataset 987 MB; we need events only) | 2.76 M events: view / addtocart / transaction, ms timestamps, 1.4 M visitors; no exposure. **Needs a Kaggle API token on muthur** (`~/.kaggle/kaggle.json`); if none, skip it (BLOCKER for Luka). |
| **Amazon Beauty** (McAuley 2014) | https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz (5-core, the SASRec benchmark) and/or `.../ratings_Beauty.csv` | No licence file; the page says "Please cite the following if you use the data in any way" (McAuley et al. SIGIR 2015; McAuley & Leskovec) | 5-core **44,819,276 B**; ratings-only **82,432,164 B** (HTTP Content-Length); no md5 published | ratings 1–5 + day-resolution review time; no exposure, no typed events beyond rating. |

Total to download: **≈ 1.33 GB** (≈ 2.5 GB with KuaiRand-1K). Disk after unpacking: ≈ 4 GB (Last.fm tsv ≈ 2.4 GB).
Licence summary: Yambda (Apache-2.0) and KuaiRand (CC BY-SA) are the permissive ones; Last.fm, ML-1M, RetailRocket
are non-commercial/research. All use here is offline research with no redistribution: nothing is committed, nothing
shipped. Cite them if any result reaches the presentation.

## 2. What the adapter produces (details: `adapters.py` docstring)

Each output folder has the `make_synth.py` layout (`train.csv`, `evaluation.csv`, `eval_labels.csv`, `truth.npz`), so
lane A, lane B and the market run on it unchanged, plus `histories.jsonl` (INTERFACE histories with typed events),
`row_meta.csv` (pos / real_neg / pop row source; `uniform_exposure` = uniform random exposure, KuaiRand `is_rand`
only; `rec_exposure` = recommender-driven, Yambda `is_organic == 0` / KuaiRand `is_rand == 0`) and `meta.json`.
- Clicks = positive records (play/replay, click/like, view, rating ≥ 4). Slates = the positive + up to
  `--max-real-neg` real negatives near in time (skips, un-clicked exposures, low ratings, dislikes) + popularity
  samples. Left-over real negatives become no-click events.
- Time is moved onto the Phase 1 calendar (train 2025-01-20..26, eval = each user's first event from 2025-01-27).
- **Caveat 1: the labels in (a) AUC are REAL; everything that reads `truth.npz` is semi-synthetic.** truth.npz is a
  rank-8 SVD of the PRE-CUTOFF positives put through our Phase 1 MNL (it never sees the eval labels). Outputs built
  before this fix used all positives, so their "Bayes (p_true)" / "oracle" numbers were optimistic: rebuild them. The listener-simulation
  numbers (solo chosen, 3-market) measure "real tastes, our choice rule".
- **Caveat 2:** shown-not-chosen items are mostly popularity samples, so slate AUC partly measures "real positive vs
  popular item". KuaiRand is the exception (real exposures); its `uniform_exposure` rows are the unbiased (IPS)
  slice. Yambda's `rec_exposure` rows are recommender-driven, NOT random: never use them as an IPS slice.
- **Caveat 3:** with dense skips (music), default `--max-real-neg 9` absorbs nearly all skips into click slates, so
  click share ≈ 1. Use `--max-real-neg 2` on Yambda/Last.fm to get real no-click events (Phase 1 had many).

## 3. Commands (muthur, 48 cores; run in a separate worktree so the rehearsal checkout `tk` is untouched)

**Do not start before the 10 Nov rehearsal block ends (23:00 UTC) unless it fits inside the agreed cores.** Total ≈ 2–3 h
wall on ≤ 36 cores, dominated by SASRec.

```bash
cd ~/work/nesto/huawei
git -C tk fetch origin marsellus/datasets && git -C tk worktree add ../tkd origin/marsellus/datasets
PY=${PY:-python3}; R=$PWD/public_raw; O=$PWD/public_conv; mkdir -p $R $O
$PY tkd/phase2/data/test_adapters.py | tail -1                      # must end "113 passed, 0 failed" (~1-2 min)

# ---- 1. downloads (≈ 1.3 GB; check every size / checksum below before converting)
mkdir -p $R/lastfm $R/ml1m $R/kuairand $R/yambda $R/retailrocket $R/amazon
wget -nv -O $R/lastfm/lastfm-dataset-1K.tar.gz https://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-1K.tar.gz
wget -nv -O $R/ml1m/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
wget -nv -O $R/ml1m/ml-1m.zip.md5 https://files.grouplens.org/datasets/movielens/ml-1m.zip.md5
wget -nv -O $R/kuairand/KuaiRand-Pure.tar.gz https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz
wget -nv -O $R/yambda/multi_event.parquet https://huggingface.co/datasets/yandex/yambda/resolve/main/flat/50m/multi_event.parquet
wget -nv -O $R/amazon/reviews_Beauty_5.json.gz https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz
kaggle datasets download retailrocket/ecommerce-dataset -f events.csv -p $R/retailrocket && \
  (cd $R/retailrocket && { unzip -o events.csv.zip 2>/dev/null || true; })      # needs ~/.kaggle/kaggle.json
stat -c '%s %n' $R/*/*        # expect 672741554 lastfm, 47432272 KuaiRand-Pure, 384465869 multi_event, 44819276 Beauty_5,
                              # 94237913 events.csv; ml-1m.zip ≈ 6 MB
md5sum $R/kuairand/KuaiRand-Pure.tar.gz        # 0820331067a3784d9691136f772b35a7
sha256sum $R/yambda/multi_event.parquet        # b92f6c97277a554c8a7d6cfea900eca51639fd53a3e6c4fa58b82e35fd35804d
(cd $R/ml1m && cat ml-1m.zip.md5 && md5sum ml-1m.zip)
tar -xzf $R/lastfm/lastfm-dataset-1K.tar.gz -C $R/lastfm && md5sum $R/lastfm/lastfm-dataset-1K/userid-timestamp-artid-artname-traid-traname.tsv
                                               # 64747b21563e3d2aa95751e0ddc46b68
(cd $R/ml1m && unzip -o ml-1m.zip) ; tar -xzf $R/kuairand/KuaiRand-Pure.tar.gz -C $R/kuairand
find $R/kuairand -name 'log_*_pure.csv'        # 3 files: standard 4/08-4/21, standard 4/22-5/08, random 4/22-5/08
```
If grouplens fails TLS (it did through our cloud proxy, not necessarily on muthur), report it; don't disable TLS.

```bash
# ---- 2. conversions (≈ 1-4 min each, 1 core each; run in parallel). Two sizes per dataset:
#      "A" for lane A / SASRec (≤ 3000 users, ≤ 20k items), "M" for market worlds (≤ 2000 users, ≤ 5000 items:
#      the market's dense item-item matrices cap it at ~20k items; 5k keeps rounds fast)
KR=$(find $R/kuairand -name 'log_*_pure.csv' | sort | tr '\n' ' ')
declare -A RAW=( [lastfm]="$R/lastfm/lastfm-dataset-1K/userid-timestamp-artid-artname-traid-traname.tsv"
  [movielens]="$R/ml1m/ml-1m/ratings.dat" [kuairand]="$KR" [yambda]="$R/yambda/multi_event.parquet"
  [retailrocket]="$R/retailrocket/events.csv" [amazon]="$R/amazon/reviews_Beauty_5.json.gz" )
declare -A EXTRA=( [lastfm]="--max-real-neg 2" [yambda]="--max-real-neg 2" [retailrocket]="--min-user-pos 3" )
for d in "${!RAW[@]}"; do
  [ -e "${RAW[$d]%% *}" ] || { echo "SKIP $d (no raw file)"; continue; }
  ( $PY tkd/phase2/data/adapters.py $d --raw ${RAW[$d]} --out $O/${d}_A --max-users 3000 --max-items 20000 ${EXTRA[$d]} \
      > $O/${d}_A.log 2>&1
    $PY tkd/phase2/data/adapters.py $d --raw ${RAW[$d]} --out $O/${d}_M --max-users 2000 --max-items 5000 ${EXTRA[$d]} \
      > $O/${d}_M.log 2>&1 ) &
done; wait
tail -n1 -q $O/*_A.log $O/*_M.log | cut -c1-400     # meta.json lines: events, click share, real-neg share, world c0
md5sum $O/*/train.csv $O/*/evaluation.csv > $O/MD5SUMS
```
Read every `meta.json` before evaluating: `train_events` ≥ 5,000, `eval_events` ≥ 500, `eval_click_share` and
`share_real_neg` sensible. If a dataset has too few events in the 7-day train window, rerun it with `--cut-q 0.9` or
`--max-users 6000` and say so.

```bash
# ---- 3. evaluations (6 datasets in parallel, cores per job in brackets)
for d in lastfm movielens kuairand yambda retailrocket amazon; do
  [ -d $O/${d}_A ] || continue
  # lane A [6 cores, ≈ 5-15 min]: (a) AUC on REAL held-out labels; (b) listener sims on the fitted world (semi-synthetic)
  N_THREADS=6 $PY tkd/phase2/offer/test_offer.py --data $O/${d}_A > $O/${d}_laneA.txt 2>&1 &
done; wait
for d in lastfm movielens kuairand yambda retailrocket amazon; do
  [ -d $O/${d}_A ] || continue
  # SASRec [6 threads, ≤ 2 × 30 min by --budget]: fit < day 5, test days 5-7; oracle = leaky reference (caveat 1)
  OMP_NUM_THREADS=6 $PY tkd/phase2/sasrec/test_sasrec.py --data $O/${d}_A --seeds 0,1 --epochs 20 --budget 1800 \
      --oracle > $O/${d}_sasrec.txt 2>&1 &
done; wait
export TK_REPO=$PWD/tkd
for d in lastfm movielens kuairand yambda retailrocket amazon; do
  [ -d $O/${d}_M ] || continue
  # market policies [4 workers, ≈ 5-20 min]: baseline / greedy / compete / compete(mnl) / learner, 3 seeds,
  # world = fitted from real tastes, history = the converted train.csv
  $PY tkd/phase2/market/eval_policies.py --out $O/mk_${d} --from-synth $O/${d}_M --seeds 0,1,2 --workers 4 \
      > $O/${d}_market.txt 2>&1 &
done; wait
# lane A as a market agent through 4 rounds, one world per dataset [4 cores, ≈ 5 min each]. --limit 300: this measures
# offer quality, not speed (on a 4-core laptop the in-round LightGBM fit hit the 60 s limit on a 1.7k-item fixture world)
for d in lastfm movielens kuairand yambda retailrocket amazon; do
  [ -d $O/${d}_M ] || continue
  $PY tkd/phase2/market/run_round.py init --market $O/mkA_${d} --from-synth $O/${d}_M --seed 1 --n-req 1000 --limit 300
  for r in 1 2 3 4; do $PY tkd/phase2/market/run_round.py round --market $O/mkA_${d} --round $r \
      --sub us=tkd/phase2/market/agents/laneA --cores 4; done
  $PY tkd/phase2/market/run_round.py status --market $O/mkA_${d} > $O/${d}_mkA.tsv
done
```
Wall-time estimates (48 cores): downloads 5-15 min; conversions ≈ 5 min (parallel); lane A ≈ 15 min (parallel);
SASRec ≤ 1 h (budget-capped, 36 threads total); market ≈ 20-30 min; lane-A market ≈ 30 min. **≈ 2-2.5 h total.**
Measured basis: the adapter converts 1.5 M records / 220 k events in 26 s on a 4-core box; the fixture world ran
eval_policies (2 policies, 1 seed, 200 requests) in 4 s; SASRec CPU was ~27 s/epoch per 6 k clicks on the 4-core box,
so real sets will hit `--budget` (that's why it's there; report the epochs reached).

## 4. What to post (results only)
Per dataset, one line each: lane A (a) AUC `score()` / aff_mean / popularity (REAL labels) and (b) solo + 3-market
shares; SASRec slate AUC and HR@10 vs pop / recent+pop with CIs and epochs reached; market table (mean share per
policy, paired diff vs baseline). Then the one question: **does any rung collapse on real logs** (e.g. GBDT < raw taste,
SASRec ≤ popularity, learner < baseline on most datasets)? Attach `meta.json` of each conversion and `MD5SUMS`.
Failures verbatim. Delete `public_raw/` after the study if disk is tight; never copy any of it into a repo or to the venue.
