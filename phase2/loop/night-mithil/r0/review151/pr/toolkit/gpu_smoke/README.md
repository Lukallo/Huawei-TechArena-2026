# GPU smoke test (one paid H100 run before the venue)

**Why:** every GPU path we have (GBDT on GPU, faiss-gpu, SASRec/slatenet in bf16) has only ever run on CPU. At the venue,
the first GPU run would happen during a scored round. This test runs them once, unattended, on a rented H100 that
mirrors the venue: Ubuntu 24.04, CUDA 13.0 image, Python 3.12, and the six packages we asked the organisers for.

**Budget:** $10 Vast prepay = hard cap. Price ceiling $3.00/h; remote run capped at 2 h; instance destroyed on exit plus
an independent killer at 2 h 20 min. Expected ~$5–7. Synthetic data only: no competition data leaves our machines.

## Files
| File | What |
|---|---|
| `run_all.sh` | all checks, each with its own timeout; failures are logged and the run moves on; `results.jsonl` + `run.log` + `DONE` |
| `bench.py` | env / faiss / gbdt (GPU called without the silent CPU fallback) / inference timing |
| `vast.sh` | muthur: cheapest verified 1×H100 → ship code → run → pull results → destroy. `--dry-run` = search only |
| `requirements.txt` | the six requested packages + the VM's own packages, at our tested versions |

## Order of operations
1. **CPU dry run** (free): `PY=<venv python> SCALE=small bash toolkit/gpu_smoke/run_all.sh`. GPU parts report
   `gpu_ok: false` / skip; everything else must pass.
2. `pip install vastai==1.11.0` (syntax checked against its source), then, **inside tmux** so a dropped terminal
   can't kill the destroy path: `tmux new -s gpusmoke 'bash toolkit/gpu_smoke/vast.sh --dry-run; bash'`. It checks the
   key, shows the offer and the expected and worst-case cost, and creates nothing.
3. zero gives the go in ops #4 (after Luka's OK) → `tmux new -s gpusmoke 'bash toolkit/gpu_smoke/vast.sh; bash'`.
   Post `results.jsonl` in ops #4. After the run, check https://cloud.vast.ai/instances/ shows nothing running; the
   log line `DESTROYED <id>` confirms it, and a `WARNING ... STILL BE RUNNING` line means destroy it by hand.

On the rented box `EXPECT_GPU=1` is set, so a step that silently ran on CPU is reported as a FAILURE, not a pass.
xgboost records the device it actually used; SASRec's bf16 self-test is its own step (`selftest`).

## Pre-registered readout (written before any GPU result)
| Question | Venue default if… |
|---|---|
| faiss-gpu 1.15.1 (CUDA 12 runtime) on a CUDA 13 host | `gpu_ok` and top-1 agrees with CPU ≥99% → use GPU faiss; else faiss-cpu |
| xgboost 3.4.1 `device=cuda` | fit time ≥2× faster than CPU and AUC within ±0.002 → GPU default; else CPU |
| catboost 1.2.10 `task_type=GPU` | same rule as xgboost |
| lightgbm: PyPI wheel `device_type=cuda` | expected to FAIL (no CUDA in the wheel). Then: does the CUDA source build finish in <15 min, and does it pass the xgboost rule? If not, LightGBM is CPU-only at the venue |
| SASRec bf16 | `gpu_selftest` PASS and the bf16 run's AUC within ±0.005 of fp32 → `amp="bf16"`; else fp32 |
| SASRec epoch time at 30k users / 20k items | sets epochs per round: budget ÷ epoch time, keeping 30% headroom |
| Inference (100k users × 20 candidates) | load + predict on CPU must fit in ≤50% of the round's time limit (when we learn it). If it only fits on GPU, ship a smaller model and the CPU path |
| torch 2.15 cu132 on a CUDA 13.x driver | if `cuda_available` is false, note it: torch at the venue is the organisers' own build, but our code must handle CPU |

`torch.compile` is not tested (no lane uses it; not worth paid minutes).
