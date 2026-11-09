# GPU smoke test results (run 1, 2026-11-09). PARTIAL: steps still running; final update follows

Readout rules were written before the run (README.md, "Pre-registered readout"). Raw log: `runs/2026-11-09/instance.log`
(container stdout from the Vast log API; no secrets, checked). Driver: `vast_api.py` @ ee0e472, launched by zero.

## Run
| Item | Value |
|---|---|
| Machine | Vast instance 59876849, verified host 260094: **1× NVIDIA H100 80GB HBM3 (SXM)**, 52 CPUs, 443 GB RAM |
| Driver | CUDA 13.0 (`cuda_max_good` 13.0), **the same as the venue** |
| Image | `nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04`, Python 3.12.3 |
| Price | $3.694/h; cap 90 min run, kill at 110 min (driver) and 120 min (instance self-destruct) |
| Data | synthetic only (bench.py generators, make_synth.py) |

## Results so far (FACTS from the log)
| Question | Result | Venue default |
|---|---|---|
| Setup time | apt 11 s, torch 2.15.0+cu132 52 s, the six requested packages + VM packages 38 s: **<2 min in total** | fits the 20-min laptop slot easily |
| torch cu132 on a CUDA 13.0 driver | `cuda_available: true`, H100 detected, bf16 supported | **works** (minor-version compatibility) |
| faiss-gpu 1.15.1 (CUDA 12 runtime) on a CUDA 13 host | GPU search of 10k queries over 1M×64: **0.111 s vs 6.75 s on CPU (61×)**; top-1 agrees with CPU 100% | **GPU faiss** |
| xgboost 3.4.1, 2M×120, 500 rounds | GPU 11.4 s vs CPU 44.1 s (**3.9×**); AUC 0.86096 vs 0.86089; ran on `cuda:0` (checked) | **GPU** |
| catboost 1.2.10, same data, depth 8 | GPU 6.5 s vs CPU 25.7 s (**4.0×**); AUC 0.86268 vs 0.86289 (Δ −0.0002) | **GPU**. Fastest and best AUC of the three |
| lightgbm 4.7.0 PyPI wheel, `device_type=cuda` | **Fails: "CUDA Tree Learner was not enabled in this build"** (as expected). CPU: 47.2 s, AUC 0.86077 | CPU only, unless the CUDA source build (step `lgb_cuda_build`, end of the run) works |
| SASRec bf16 self-test | PASS (rel. err 0.0055) | `amp="bf16"` allowed (pending the fp32-vs-bf16 AUC check) |
| SASRec smoke | fit/score fp32 + bf16, padding/OOV, **save on GPU → load on CPU**: all PASS | CPU inference fallback works |

**Implication (inference):** LightGBM, our Phase 1 workhorse, is now the slowest GBDT on the venue GPU: CatBoost GPU is ~7×
faster at equal or better AUC on this synthetic task. The offer scorer (lane A) should default to CatBoost/XGBoost on GPU, with
LightGBM CPU as the fallback, and be re-checked on Phase 1-shaped features before switching.

## Pending in this run
SASRec timing fp32 vs bf16 (30k users / 20k items), slatenet, inference load + predict timings (GPU and CPU),
LightGBM CUDA source build (+ rerun of LightGBM on GPU).
