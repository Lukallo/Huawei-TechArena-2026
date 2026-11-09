# Lane B: SASRec template (`phase2/sasrec/`)

Causal self-attention over a user's click history (Kang & McAuley 2018), packaged for the Phase 2 offer task
(`phase2/INTERFACE.md`). Torch for training, device-agnostic; fp32 ran on an H100 in the GPU smoke test
(`toolkit/gpu_smoke/RESULTS.md`). Inference can run with numpy only (`sasrec_np.py`).

**v2 (9 Nov, branch `marsellus/sasrec-v2`), summary.** Added typed event input (play / skip / replay / shown),
full-catalogue CE, numpy-only inference, an H100 budget table and the A+B blend test. On synthetic data:
typed events and full CE do **not** beat v1 (the frozen default stays v1). The A+B blend gives a small, consistent gain
over lane A alone that **fails the pre-registered gate** (gain < 2x measured noise cost). In the market it is a wash.
The numpy path cuts cold start from ~1.5 s to ~0.2 s. Details in "v2" below.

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
m = S.fit(seq, epochs=20, time_budget_s=600)        # cuda if available; amp="bf16" only after the smoke test passes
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
- Not measured: comparison with lane A's GBDT and blend gain. That is the next test. Lane A's features include
  explicit taste fits, so the blend gain may be small (Phase 1 lesson 13).

## GPU notes: check these on the H100 first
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
- Shown-not-chosen entries in Phase 2 histories (response 0) are ignored by the encoder; only training slates use
  them (as hard negatives and in the choice MNL).
- The choice head assumes a single-pick MNL with a no-click option, the same as the synthetic generator.
  `sigmoid(u − c)` is P(click) if the item were offered alone, not P(click) against rival offers. Use `utility()`
  for the multi-offer case.
- A cold item (never in training) gets the OOV embedding: utility = 0 + OOV bias.
- Python per-user loop in `build_sequences`: about 0.5 s for 3k users. Expect around 10 s at the Phase 1 scale
  (54k users), but that has not been measured.
