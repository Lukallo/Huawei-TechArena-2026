# GPU smoke test results (run 1, 2026-11-09): FINAL

Readout rules were written before the run (README.md, "Pre-registered readout"). Raw records:
`runs/2026-11-09/results.jsonl` (one record per step, from the container stdout via the Vast log API; checked for
secrets, none). The full container log isn't in git (`*.log` is git-ignored); zero keeps a copy (md5 a0d9d065).
Driver: `vast_api.py`, launched by zero from its cloud session.

## Run
| Item | Value |
|---|---|
| Machine | Vast instance 59876849, verified host 260094: **1× NVIDIA H100 80GB HBM3 (SXM)**, 52 CPUs, 443 GB RAM |
| Driver | CUDA 13.0 (`cuda_max_good` 13.0), **the same as the venue** |
| Image | `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04`, Python 3.12.3 |
| Time | created 10:42:39, all 15 steps done 11:01:06, **destroyed 11:01:19 (verified gone)**, 18.7 min |
| Cost | $3.694/h → **≈ $1.15** (account credit $22.31 → $21.27) |
| Data | synthetic only (bench.py generators, make_synth.py 30k users / 20k items) |
| Failed attempt before it | create rejected: env > 32 KB (Vast limit). Nothing rented, $0. Fixed by splitting the payload |

## Results (FACTS from the log) and venue defaults (pre-registered rules)
| Question | Result | Venue default |
|---|---|---|
| Setup time | apt 11 s, torch 2.15.0+cu132 52 s, the six requested packages + VM packages 38 s: **<2 min** | fits the 20-min laptop slot |
| torch cu132 on a CUDA 13.0 driver | `cuda_available: true`, H100 detected, bf16 supported | **works** |
| faiss-gpu 1.15.1 (CUDA 12 runtime) on a CUDA 13 host | 10k queries over 1M×64: **GPU 0.111 s vs CPU 6.75 s (61×)**; top-1 agrees 100% | **GPU faiss** |
| catboost 1.2.10 (2M×120, 500 it, depth 8) | **GPU 6.5 s** vs CPU 25.7 s (4.0×); AUC 0.86268 vs 0.86289 | **GPU**. Fastest and best AUC |
| xgboost 3.4.1 (same data, 500 rounds) | GPU 11.4 s vs CPU 44.1 s (3.9×); AUC 0.86096 vs 0.86089; device verified `cuda:0` | **GPU** |
| lightgbm 4.7.0 **PyPI wheel** | `device_type=cuda` **fails** ("CUDA Tree Learner was not enabled"). CPU 47.2 s, AUC 0.86077 | CPU |
| lightgbm 4.7.0 **CUDA source build** (`USE_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=90`) | **builds in 51 s**; GPU 23.4 s vs CPU 46.3 s (2.0×), identical AUC 0.86077 | GPU if the organisers build it (or we build it: 51 s). Still 3.6× slower than CatBoost GPU |
| SASRec bf16 self-test | PASS (rel. err 0.0055) | n/a |
| SASRec fp32 vs bf16 (30k/20k, d=64, 5 epochs, 1.4M params) | fp32: **7 s/epoch**, 36.4 s total, slate AUC **0.628**. bf16: 39.1 s, slate AUC 0.583 (Δ −0.045) | **fp32**. bf16 is slower and worse at this size (one seed; the gap is far beyond noise) |
| SASRec smoke | fit/score fp32 + bf16, padding/OOV, **save on GPU → load on CPU**: all PASS | CPU inference fallback works |
| slatenet (MNL / BCE / list losses) | all PASS on CUDA, incl. bf16 autocast and save/load | ok |
| Inference, 100k users × 20 candidates | load ≤ 0.03 s for all. Predict: LightGBM CPU 3.3 s, XGBoost CPU 2.1 s (2M rows), **SASRec GPU 2.8 s / CPU 6.1 s** | every model fits in seconds even with no inference GPU |

## What changes for the venue (inferences; owner: marsellus)
1. **GBDT default: CatBoost GPU → XGBoost GPU → LightGBM CPU.** Re-check the AUC on Phase 1-shaped features first (muthur,
   CPU, equal rounds); on this synthetic task all three are within 0.002 AUC.
2. **SASRec: fp32.** At ~7 s/epoch, a 3-hour round allows far more epochs or a larger model than the CPU plan assumed:
   scale d/layers/maxlen and use full-catalogue CE (red-team item 11).
3. **faiss on GPU** for retrieval and kNN candidates.
4. **Inference budget:** with load ≈ 0 and predict at a few seconds, only a very tight limit (≲10 s with model loading counted)
   forces model cuts; keep the fresh-process `python -X importtime` check (red-team item 4).
5. **Packages:** our six-package request is right as sent. A LightGBM CUDA build is optional (51 s to build ourselves if pip is open).

---

# Run 2 (2026-11-09 12:37–12:57 UTC): full Phase 1 scale

**Why:** marsellus measured real Phase 1 shapes up to **~7M rows × 300 features**; run 1 tested 2M × 120. Raw records:
`runs/2026-11-09b/results.jsonl`.

| Item | Value |
|---|---|
| Machine | Vast instance 59888137, host 638511: 1× H100 SXM, driver CUDA 13.2, 24 CPUs |
| Time / cost | 20 min, **≈ $0.73** at $2.202/h; destroyed (verified) |
| Before it | attempt 1 crash-looped 17 min (`GS_CMD: unbound variable`: quotes in a Vast env value), ≈$0.65. Fixed: base64 command, env charset check, crash-loop abort |

| Question | Result (FACTS) | Venue implication |
|---|---|---|
| CatBoost GPU at **7M × 300**, 500 it, depth 8 | **fit 27.3 s**, predict 0.27 s, AUC 0.903; no OOM | the worst-case Phase 1 size trains in **<30 s**: room for big feature sets, bags, blends |
| XGBoost GPU, same data, 500 rounds | fit 47.8 s, predict 2.4 s, AUC 0.897; device `cuda:0` (checked) | second choice; CatBoost wins on speed **and** AUC again |
| SASRec fp32, default size (`main`'s test_sasrec defaults: 0.70M params), 30k users / 20k items, 5 epochs | **6.5 s/epoch**, slate AUC **0.710** | baseline |
| SASRec d=128, maxlen 100 (2.89M params) | 6.8 s/epoch, slate AUC 0.706 | no gain from size at 5 epochs |
| SASRec d=256, maxlen 200 (6.29M params) | 7.4 s/epoch, slate AUC **0.665** (worse) | bigger is worse here (under-trained / over-parameterised at 5 epochs) |

**Inferences:**
1. The H100 is far from saturated: epoch time barely moves from 0.7M to 6.3M params. Size the model on the **real data** at the venue
   (a short d × maxlen × epochs sweep in the first round), not by assumption. That is the `sasrec-v2` lane's H100 budget table.
2. GBDT compute is no longer a constraint at any Phase 1 size. Spend round time on features and validation, not waiting.
3. All synthetic; the AUC levels say nothing about the venue data, only the relative speed and stability.
