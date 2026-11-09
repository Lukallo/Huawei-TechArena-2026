# Lane B: SASRec template (`phase2/sasrec/`)

Causal self-attention over a user's click history (Kang & McAuley 2018), packaged for the Phase 2 offer task
(`phase2/INTERFACE.md`). Torch for training, device-agnostic; fp32 ran on an H100 in the GPU smoke test
(`toolkit/gpu_smoke/RESULTS.md`). Inference can run with numpy only (`sasrec_np.py`).

**v2 (9 Nov, branch `marsellus/sasrec-v2`), summary.** Added typed event input (play / skip / replay / shown),
full-catalogue CE, numpy-only inference, an H100 budget table and the A+B blend test. On synthetic data:
typed events lose to v1 (-0.007 to -0.028 AUC even with the skip gate); full CE does not change slate AUC
consistently but adds +0.004 to +0.007 next-click HR@10 on the confirm split. The frozen default stays v1. The A+B
blend gives a small, consistent gain over lane A alone that **fails the pre-registered gate** (gain < 2x measured
noise cost). In the market it is a wash. The numpy path cuts import + model load from ~1.5 s to ~0.2 s.
Details in "v2" below.

## Files
- `sasrec.py`: `build_sequences`, `fit`, `score`, `utility`, `candidates`, `save`/`load`, `export_numpy`,
  `gpu_selftest`, `encode_items`.
- `sasrec_np.py`: torch-free inference (`load`, `score`, `utility`, `candidates`) and the history -> token helpers.
- `test_sasrec.py`: `--smoke` self-test (about 20 s on CPU, now including typed / full CE / numpy checks) and the
  synthetic benchmark (`--variants "v1:;v2:skips=1,loss=full"`, `--dump` for toolkit/valid.py).
- `blend_ab.py`: the A+B blend test (dev weight, held-out AUC and single-offer chosen rate, valid.py gates).
- `budget.py`: the `--d/--layers/--maxlen` timing table; `coldstart.py`: fresh-process torch vs numpy timing.
- `PREREG_v2.md`, `ledger_v2.jsonl`: the v2 pre-registration and the valid.py ledger.
- `../market/agents/laneAB/`: lane A + SASRec blend as a market agent (stages: recent/popular, A, A+B).

## Usage
```python
import sys; sys.path.insert(0, "phase2/sasrec")
import sasrec as S
seq = S.build_sequences(train_rows, before=None)    # polars/pandas DataFrame or csv path, Phase 1 columns
m = S.fit(seq, epochs=20, time_budget_s=600)        # cuda if available; keep fp32 (bf16 was slower and worse on the H100)
p = S.score(m, histories, cand)                     # (n_users, k) P(click | offered alone); -inf where cand == -1
z = S.score(m, histories, cand, out="logit")        # u - c, for blending with lane A (rank or logit space)
u, c = S.utility(m, histories, cand)                # item utilities + no-click logit, for lane C's multi-offer MNL
top = S.candidates(m, histories, k=50)              # top-k item ids from the choice head (exclude_history=True option)
S.save(m, "sasrec.pt"); m = S.load("sasrec.pt")     # load(path, dev=torch.device("cpu")) moves a GPU model to CPU
# v2 options
seq = S.build_sequences(train_rows, skips=1)        # + 1 shown-not-clicked item per slate as a typed "skip" token
m = S.fit(seq, loss="full")                          # typed=True follows from skips; loss="full" = whole-catalogue CE
S.export_numpy(m, "sasrec_np.npz")                   # then, in a fresh process without torch:
import sasrec_np as SN; mn = SN.load("sasrec_np.npz"); p = SN.score(mn, histories, cand)   # = S.score to ~1e-6
```
- `histories`: `list[list[(item_id, timestamp, response)]]`. Response codes: 1 = click / play, 0 = shown-not-chosen /
  skip, 2 = replay, 3 = shown (no interaction). A v1 model uses only clicks (1, 2); a typed model (v2, trained with
  `skips > 0`) uses every entry with its type. Within one timestamp clicks come first. The last `maxlen` (50) tokens
  are used. Item ids are dense ints. If the training rows had string ids, the vocabulary is
  stored in the model: `S.encode_items(m, raw_ids)` maps them (unknown → -1 → an OOV token with zero embedding).
  Pass `item_vocab=` to `build_sequences` to share lane A's factorisation.
- `build_sequences` columns: `user_id, item_id, timestamp, clicked` (required); `event_id` (else a slate is
  user + timestamp); `history_item_ids, history_timestamps` (optional JSON lists; they add pre-period clicks).
  `before=T` keeps rows with `timestamp < T` (leak-free split).
- Round loop on site: refit is not needed between rounds; append the released responses to `histories` and call
  `score` again. Refit (or fine-tune) only if new clicks are numerous.

## Model
- Tokens: `[BOS, click_1 .. click_n]`, left-aligned, padding at the end, so the causal mask alone keeps real
  positions away from padding (no key-padding mask, no NaN rows). Input = item embedding + learned position +
  time-gap bucket (log2 minutes since the previous click). 2 pre-norm layers, 2 heads, d = 32, dropout 0.2.
- `mean_pool=True` (default) adds a causal mean of the history item embeddings to the encoder output. This is
  not in the paper; on the dev split it made learning faster and better (below). `mean_pool=False` is plain SASRec.
- Two heads on one shared state `h` and one tied item table `E`:
  - `next`: sampled softmax of the true next click vs 100 uniform items + the 9 shown-not-clicked items of that
    click's slate (`hard_neg=True`). Trains on every click, including pre-period clicks from history columns.
  - `choice` (`exposure=True`): MNL over each shown slate + a learned no-click logit `c = MLP(h)`, on all slates
    (no-click slates included). `u_i = h·E_i + b_i + w_rep·1[i in history]`.
  - Loss = 3 × next + 1 × choice. `score` = `sigmoid(u_i − c)` = P(click) if the item were offered alone.

## Dev-split selection (days 0–4 fit, day 4 validation; config chosen here, then frozen)
Synthetic data: `make_synth.py --users 3000 --items 2000` (seed 0). Val = global AUC of `score()` on day-4 slates.
Reference ceilings on that split (truth.npz, evaluation only): true generator 0.859; true item vectors with
user = mean of history items 0.807. Popularity 0.500.

| config (20 epochs unless noted) | best val AUC |
|---|---|
| d64, bs128, lr1e-3, 10 epochs, no mean-pool | 0.594 |
| d64, bs32, lr2e-3, 15 epochs, no mean-pool | 0.687 |
| d64, bs32, lr5e-3, 30 epochs, no mean-pool | 0.625 |
| d64, emb init 0.2, dropout 0.1, 30 epochs, no mean-pool | 0.620 |
| d64 + mean-pool | 0.705 |
| d64 + mean-pool, wd 0.05 | 0.700 |
| d32 + mean-pool | 0.700 |
| d16 + mean-pool | 0.653 |
| d32 + mean-pool, choice loss only (w_next 0) | 0.617 |
| d32 + mean-pool, w_next 0.2 | 0.663 |
| d32 + mean-pool, no hard negatives | 0.703 |
| d32 + mean-pool, 400 negatives | 0.704 |
| **d32 + mean-pool, w_next 3 (frozen default)** | **0.715** |

Single seed each; differences under ~0.01 are within noise. The main finding: learning the item vectors is the
bottleneck (0.807 with true vectors vs ~0.71 learned). The next-click loss on all clicks (including pre-period
history clicks) is what helps most, because slates alone are too few.

## Pre-registration (written before the confirm run)
- Change: the frozen default above (d 32, bs 32, lr 2e-3, 20 epochs, w_next 3, hard negatives, mean-pool, gap
  buckets, maxlen 50). No tuning on the confirm split.
- Confirm split: fit on train.csv rows with timestamp < day 5; test on days 5–7 (rows' own history columns only).
  Seeds 0 and 1. Ablations (seed 0): `exposure=False` (next head only); `mean_pool=False` (plain SASRec).
- Pass rules:
  - **P1:** `score()` global AUC on held-out shown slates beats popularity by ≥ 0.05, with the 95% user-bootstrap
    CI of the difference above 0, for both seeds.
  - **P2:** next-head HR@10 beats both popularity and "most recent clicks + pop fill", with both 95% CIs above 0.
    (Dev showed parity with popularity, so I expect P2 to fail. It is registered anyway.)
- Reported without a pass rule: within-slate AUC, NDCG@10, oracle ceiling, ablations, timings, parameter count.

## Confirm results (run once, 9 Nov, CPU with 4 threads; `--split-day 5 --end-day 7 --seeds 0,1 --oracle`)
Fit on 49,129 clicks / 26,398 slates (days < 5, plus pre-period history clicks). Test: 10,625 slates (106,250 rows),
6,593 next clicks. The CIs are 95% user-bootstrap CIs of the paired difference.

| model | HR@10 | NDCG@10 | slate AUC (global) | slate AUC (within) | ΔAUC vs pop [CI] |
|---|---|---|---|---|---|
| popularity | 0.0328 | 0.0158 | 0.506 | 0.506 | |
| most recent clicks + pop fill | 0.0399 | 0.0188 | 0.521 | 0.521 | |
| **SASRec seed 0** | 0.0572 | 0.0291 | **0.732** | 0.733 | +0.226 [+0.219, +0.236] |
| **SASRec seed 1** | 0.0555 | 0.0291 | **0.726** | 0.728 | +0.221 [+0.213, +0.229] |
| ablation: exposure off (next head only) | 0.0648 | 0.0337 | 0.713 | 0.716 | +0.208 [+0.200, +0.213] |
| ablation: plain SASRec (no mean-pool) | 0.0549 | 0.0289 | 0.694 | 0.695 | +0.189 [+0.181, +0.197] |
| oracle (true generator, truth.npz) | | | 0.858 | 0.847 | |

- **P1 PASS** for both seeds (+0.226 and +0.221, CIs above 0).
- **P2 PASS** for both seeds. ΔHR@10 vs pop: +0.024 [+0.018, +0.030] and +0.023 [+0.016, +0.029]. Vs recent:
  +0.017 [+0.011, +0.023] and +0.016 [+0.010, +0.021]. My dev expectation of parity came from an earlier config
  (w_next 1, d 64, bs 128).
- HR@10 uses the next head. The choice head's top 10 is at popularity level for HR (0.030–0.032). That is
  expected: next clicks follow what is shown, and the choice head deliberately ignores exposure.
- The exposure flag trades about −0.008 HR@10 for about +0.016 slate AUC (seed 0 vs ablation, one seed each).
  For offering, the slate AUC is the relevant number.
- Seed spread: 0.006 AUC (two seeds). The gap to the oracle (0.13) is mostly item-vector estimation: true item
  vectors with a mean-of-history user give 0.807 on the dev split.
- Train time on CPU (4 threads): 46–55 s for 20 epochs. 89,707 parameters (2,000 items, d 32). `build_sequences`
  takes 0.5 s. The smoke test takes 6 s.
- Comparison with lane A's GBDT and the blend gain: measured in v2 (section "A+B blend" below). Lane A's features include
  explicit taste fits, so the blend gain may be small (Phase 1 lesson 13).

## v2 (9 Nov): typed events, full CE, numpy inference, A+B blend
Pre-registration: `PREREG_v2.md` (committed 97b3607 before any blend / confirm / market read). Machine: shared 4-core
box, torch 2 threads, N_THREADS=2. Load average was 8-13 from other agents for most of the runs, so **every wall time
here is inflated and noisy** (the same v1 fit took 85 s, 92 s and 999 s on different runs).

### Typed event input (red-team item 7)
- `build_sequences(skips=n)` adds n random shown-not-clicked items of every slate (no-click slates included) as type
  "skip" tokens, ordered after the slate's click so the state that predicts a click never sees its own slate.
  `fit(typed=True)` (automatic when skips > 0) adds an event-type embedding (0 BOS/pad, 1 play, 2 skip, 3 replay,
  4 shown; zero init), a separate causal mean of skip items (scale `mp_neg`, init 0), and a per-type gate on the item
  embedding (1 for clicks, **0 at init for skip / shown**). The repeat feature and the click mean use clicks only.
- Why the gate: the SASRec state is the hidden vector at the last token, and with skips that token is usually a
  random skipped item whose embedding sits in the residual stream. Without the gate typed models lost 0.04 AUC.
- Dev (dataset seed 0, fit < day 4, test day 4, 5,265 slates, one model seed; 90% user-bootstrap intervals of the
  paired difference vs v1):

| variant | slate AUC | dAUC vs v1 [90%] | dHR@10 vs v1 [90%] | CPU s/epoch (contended) |
|---|---|---|---|---|
| v1 (frozen default) | 0.7133 | | | 4.3 |
| v1 + full-catalogue CE | 0.7091 | -0.0042 [-0.0068, -0.0013] | -0.0015 [-0.0062, +0.0029] | 14.5 |
| typed, skips 1 (no gate) | 0.6743 | -0.0389 [-0.0453, -0.0328] | -0.0034 [-0.0102, +0.0031] | 32.9 |
| typed, skips 1, full CE (no gate) | 0.6762 | -0.0371 [-0.0435, -0.0307] | +0.0003 [-0.0059, +0.0063] | 27.9 |
| typed, skips 1, maxlen 100 (no gate) | 0.6618 | -0.0515 [-0.0588, -0.0437] | -0.0136 [-0.0207, -0.0068] | 68.7 |
| **typed, skips 1, gated (v2 default for typed input)** | 0.7060 | -0.0073 [-0.0127, -0.0022] | -0.0043 [-0.0106, +0.0021] | 39.0 |

- Verdict (pre-registered E1): no typed variant beats v1 on dev, so **v2 = v1 for scoring** and the E1 confirm is moot.
  Typed input is a negative result on this generator, which has no skip signal beyond "not chosen from a
  popularity-sampled slate" (Phase 1: a no-click slate is worth ~1/15 of a click). It stays as an option for venue
  data whose skips / replays are real listening events. Reported-only confirm on dataset seed 1 below.

Reported-only confirm (dataset seed 1, fit < day 5, test days 5-7, 10,280 slates; 90% user-bootstrap intervals of
the paired difference; the intervals cover data sampling, not training-seed variance, which was 0.006 AUC in v1):

| model (seed 0) | slate AUC | dAUC vs v1 [90%] | HR@10 | dHR@10 vs v1 [90%] |
|---|---|---|---|---|
| v1 | 0.7217 | | 0.0688 | |
| v1 + full CE | 0.7256 | +0.0039 [+0.0018, +0.0057] | 0.0760 | +0.0072 [+0.0037, +0.0107] |
| typed, skips 1, gated | 0.6940 | -0.0278 [-0.0325, -0.0231] | 0.0541 | -0.0147 [-0.0195, -0.0097] |
| oracle (truth.npz) | 0.8595 | | | |

Second model seed (seed 1, v1 vs full CE only): v1 AUC 0.7297, full CE 0.7288, dAUC -0.0009 [-0.0022, +0.0006];
HR@10 0.0688 vs 0.0729, dHR@10 +0.0041 [+0.0005, +0.0074].

### Full-catalogue CE (red-team item 11)
`fit(loss="full")`: softmax of the next click over all items (logits H E^T + b + w_rep * repeat), against v1's sampled
loss (100 uniform + 9 hard negatives). Slate AUC (what offering uses): -0.0042 dev, +0.0039 / -0.0009 confirm (two
seeds): no consistent effect. Next-click HR@10 (what `candidates(head="next")` uses): -0.0015 dev, +0.0072 / +0.0041
confirm, both confirm intervals above 0. So: full CE is not the default for scoring; it is a small plus for
next-click candidate generation. CPU cost per epoch ranged 0.7x-3.4x of sampled across contended runs. Memory per batch = (targets in the batch) x n_items floats: bs 32 at 20k items ~ 1600 x
20k = 128 MB; bs 256 ~ 1 GB, fine on an H100. On the GPU its cost is one matmul; try it there only if the venue
catalogue has a strong popularity tail (where sampled negatives are known to bias the head).

### H100 budget table (red-team item 3), `budget.py`
Anchor (FACT, gpu_smoke run 1): H100 fp32, d 64, 2 layers, maxlen 50, bs 32, 30k users / 20k items: 7 s/epoch.
Same config on this CPU (2 threads, contended): 73.1 s/epoch, so R = 10.4. Each row is timed for one epoch on the 3k
set, scaled to 30k users by the chunk-count ratio and divided by R. **All H100 numbers are ESTIMATES** and, because
the GPU is launch-bound at bs 32, upper bounds for the bigger configs. Single contended measurements: the d 64 row
extrapolates to ~10 s against the measured 7 s, so read them as +-40%.

| d | layers | maxlen | skips | loss | bs | params (2k items) | CPU s/epoch, 3k users (measured, 1 run) | H100 s/epoch, 30k users / 20k items (ESTIMATE) |
|---|---|---|---|---|---|---|---|---|
| 32 | 2 | 50 | 0 | sampled | 32 | 89,707 | 3.2 | ~3 |
| 64 | 2 | 50 | 0 | sampled | 32 | 208,043 | 9.9 | ~10 (measured: 7) |
| 64 | 2 | 50 | 0 | full | 32 | 208,043 | 8.2 | ~8 |
| 128 | 2 | 50 | 0 | sampled | 32 | 543,019 | 8.8 | ~8 |
| 64 | 4 | 50 | 0 | sampled | 32 | 274,987 | 7.5 | ~7 |
| 64 | 2 | 100 | 0 | sampled | 32 | 211,243 | 7.9 | ~8 |
| 64 | 2 | 100 | 1 | full | 32 | 211,569 | 8.2 | ~8 |
| 64 | 2 | 200 | 1 | full | 32 | 217,969 | 17.0 | ~16 |
| 128 | 4 | 200 | 1 | full | 32 | 827,825 | 50.2 | ~48 |
| 128 | 4 | 200 | 1 | full | 256 | 827,825 | 54.2 | ~52 |

Reading: up to d 128 / 4 layers / maxlen 100 the epoch time hardly moves. At bs 32 both CPU and GPU pay a fixed
cost per batch, and the batch count is set by the number of chunks, not by the model size. So on the H100 the model
size is close to free up to ~1M parameters; maxlen 200 with skips and 4 layers is the first config that costs ~5x.
bs 256 did not help on CPU (same work, fewer and bigger batches); on the GPU it should, because there the per-batch
cost is launch overhead (not measured: estimate). Full CE at 20k items adds a (targets x 20k) matmul per batch:
negligible on the H100, about 10x the 2k-item cost on CPU (the CPU rows above use 2k items).

How to use it: epochs per round = 0.7 x training budget / (s per epoch). At ~10 s/epoch even a 30-minute slot allows
~100 epochs of the d 64 model; the constraint at the venue is the inference limit, not training. For full CE or
bs 256, scale lr by sqrt(bs / 32) and check val AUC (bs 128 at lr 1e-3 learned much worse on CPU in v1).

### Numpy inference (red-team item 4), `sasrec_np.py` + `coldstart.py`
`S.export_numpy(m, path)` writes every inference weight to one .npz (0.53 MB at 2k items, d 32). `sasrec_np` repeats
the encoder in numpy (pre-norm layers, causal attention; the last layer computes only the query row it needs) and
matches `S.score` to < 1e-6 in logit (smoke test asserts < 1e-4; checksums identical). Fresh process, 10k users x 50
candidates, 40 typed history events each, 2 threads, contended box, median of 3:

| path | `-X importtime` (top level) | import + load model | score 10k x 50 | fresh-process wall |
|---|---|---|---|---|
| torch (`import torch, sasrec`; `S.load`) | 1.10 s | 1.48 s | 7.38 s | 9.60 s |
| numpy (`import sasrec_np`; `SN.load`) | 0.05 s | 0.16 s | 4.04 s | 4.39 s |

Most of the scoring time is the per-user Python loop in `histories_to_tokens` (both paths). Precomputing user vectors
at submit time is not needed: the numpy encoder is already faster than torch on CPU here.

### A+B blend (red-team item 5), `blend_ab.py` (E2) and `agents/laneAB` (E3)
Blend = (1-w) logit(p_A) + w z_B (z_B = SASRec u - c), w chosen on a dev split (fit < cut - 2 days, choose on the last
2 train days), then both refit on all of train.csv and tested on the evaluation events (one slate per user). B = v1.

| dataset seed | AUC A | AUC B | dev w (logit / rank) | AUC blend - A [90%] (P sel / conf) | 2 x noise | chosen A | chosen blend - A [90%] (P sel / conf) | 2 x noise | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.7507 | 0.7168 | 0.10 / 0.20 | +0.0022 [+0.0008, +0.0035] (0.97 / 0.95) | 0.0125 | 0.5723 | +0.0147 [+0.011, +0.019] (1.00 / 1.00) | 0.047 | FAIL |
| 0 | 0.7467 | 0.7281 | 0.05 / 0.15 | +0.0015 [+0.0011, +0.0020] (0.99 / 1.00) | 0.0019 | 0.5887 | +0.0044 [+0.0019, +0.0070] (1.00 / 0.88) | 0.0096 | FAIL |

- Rank blend: AUC +0.0021 / +0.0027, chosen +0.0140 / +0.0048, also FAIL on noise. Logit correlation A vs B: 0.73 / 0.79.
- **Verdict (pre-registered E2): FAIL.** The gain is real in both halves on both datasets, but smaller than twice the
  measured cost of adding a shuffled B at the same weight. Caveat: for the chosen rate the noise was measured, as
  implemented before the run, with z_B shuffled across all (user, candidate) pairs; the experiments standard prescribes
  a within-group (within-user) shuffle, which would likely give a smaller cost. That variant was not run (it would be
  a post-hoc rule change).
- Market (E3, one round, seeds 5 and 6, rivals popular / recent / coclick, laneA then `--retry` laneAB, W 0.1):

| market seed | exp. credit / request laneA | laneAB - laneA (paired, +- SE) | offers changed | SASRec epochs | laneAB wall |
|---|---|---|---|---|---|
| 5 | 0.2986 | -0.0093 +- 0.0051 | 46% | 30 | 66 s |
| 6 | 0.2786 | +0.0094 +- 0.0055 | 58% | 30 | 54 s |

  A wash (mean +0.0000). These runs used `--limit 300 --cores 0` (deviation from the registered 60 s): with the
  registered `--cores 2` the harness pins to CPUs 0-1, where other agents' jobs ran, so SASRec trained at ~44 s/epoch
  (vs 3.4 s unpinned). At 60 s the agent was killed after LightGBM (41 s under that contention) and its stage-1 lane A
  offers counted (the staged fallback works). At 300 s pinned it reached 5-6 epochs: -0.0060 +- 0.0039 / +0.0012 +- 0.0044.
- The blend changes many picks at small w: 42% / 15% of single offers (seeds 1 / 0, synthetic) and 46-58% of market
  offers, for +0.015 / +0.004 chosen rate. Inference (not tested): lane A's top candidates are near-ties, so a small
  B term reorders them often; that makes the blend's market effect high-variance.

### Recommendation
Keep lane A alone as the default scorer. Keep the laneAB agent and `sasrec_np` ready for the venue: if round-1 feedback
or real data show a sequence signal (order, recency, skips), rerun `blend_ab.py`-style dev weighting on the released
responses. On synthetic data there is no sequence signal by construction, so this test cannot show one.

## GPU notes: check these on the H100 first
0. Facts from the H100 smoke test (`toolkit/gpu_smoke/RESULTS.md`): fp32 7 s/epoch at 30k users / 20k items (d 64);
   bf16 slower and -0.045 AUC, so use fp32; save on GPU / load on CPU works. v2 adds nothing GPU-specific except
   `loss="full"` (one (targets x n_items) matmul per batch; ~1 GB at bs 256 and 20k items). Export with
   `export_numpy` after training and serve with `sasrec_np` if the inference VM has no GPU or a tight limit.
1. `python phase2/sasrec/test_sasrec.py --smoke` (about 6 s on CPU). It prints the device, torch and CUDA
   versions, runs fit/score in fp32 and then bf16 on CUDA, the padding/OOV/empty-history checks, and save/load
   including GPU → CPU. Use `amp="bf16"` only if this prints `PASS fit/score amp=bf16`.
2. `fit(amp="bf16")` runs `gpu_selftest()` first (bf16 vs fp32 encoder output, finite gradients) and falls back to
   fp32 if it fails. Losses are computed in fp32.
3. Untested on GPU: `nn.TransformerEncoder` with `is_causal=True` + an explicit mask (may pick a different SDPA
   kernel on CUDA 13), the torch build for CUDA 13, and pinned memory. Data stays on CPU and goes to the device per
   batch. At this data size the GPU will be launch-bound: raise `bs` (e.g. 256) and `lr` together only after
   checking val AUC, since bs 128 at lr 1e-3 learned much worse on CPU (table above).
4. `torch.load(..., weights_only=True)` needs torch ≥ 1.13. The checkpoint holds only tensors, lists and strings.

## Limitations
- Synthetic results only. The generator has no sequence structure (static tastes), so attention order and
  position cannot help here. On the Phase 1 real data, a sequence-only SASRec scored 0.53 AUC
  (research_notes: "ruled out"). Expect value from this lane as a taste encoder / blend member, not from order.
- Shown-not-chosen entries (response 0) are ignored by a v1 model; a typed model (v2, `skips > 0`) uses them, but
  on synthetic data typed input lost 0.007-0.028 AUC (gated) and 0.04 (ungated). On Phase 1-format data skips are
  sampled per slate (`skips=n`): training and serving must use the same n. Replay (response 2) and shown (3) types
  exist in the code but were never trained: their embeddings stay at the zero init.
- Typed sequences are longer (skips=1: ~1.5x tokens), so fewer clicks fit in `maxlen` and the CPU epoch is slower.
- `sasrec_np` repeats the torch encoder by hand (pre-norm `TransformerEncoderLayer`, ReLU feed-forward, exact GELU in
  the no-click MLP via a 1.5e-7 erf approximation). Any change to the torch model must be mirrored; the smoke test
  checks the two agree.
- All v2 timings come from a shared, heavily loaded 4-core box (load 8-13); the same fit varied 10x between runs.
- The choice head assumes a single-pick MNL with a no-click option, the same as the synthetic generator.
  `sigmoid(u − c)` is P(click) if the item were offered alone, not P(click) against rival offers. Use `utility()`
  for the multi-offer case.
- A cold item (never in training) gets the OOV embedding: utility = 0 + OOV bias.
- Python per-user loop in `build_sequences`: about 0.5 s for 3k users. Expect around 10 s at the Phase 1 scale
  (54k users), but that has not been measured.
