# Package request for the Phase 2 VM: final draft for Luka to send

**Status:** draft by marsellus, 2026-11-08. Luka sends it; agents don't contact the organisers.
**Venue VM (organisers' email, 2026-11-06):** H100, Ubuntu 24.04, CUDA 13.0, Python 3.12, PyTorch and TensorFlow
environments, common data-science packages. Package requests can be sent in advance; adding them during the event is slower.

---

## Text to send (copy and paste)

> Subject: TechArena 2026 final: package request for team <TEAM NAME>
>
> Hello,
>
> Ahead of the final, could the following Python 3.12 packages please be installed in our VM's PyTorch environment
> (latest versions compatible with the VM's CUDA 13.0 driver)? Where a GPU build exists, we'd like the GPU build.
>
> **Gradient boosting (GPU builds):** lightgbm, xgboost, catboost
> **Data handling:** polars, pyarrow, duckdb, scikit-learn, scipy
> **Recommendation and retrieval:** implicit (GPU build if available), faiss-gpu
> **Tuning and speed:** optuna, numba, onnxruntime-gpu, onnx
> **If available:** RAPIDS (cudf, cuml) for CUDA 12/13
>
> We also have three questions:
> 1. Will the **isolated inference VM** have the same packages and versions as the training VM? If not, could you share
>    its package list? We'd like to ensure our submitted inference code only uses what is available there.
> 2. Does the inference environment have a **GPU**? Is the inference **time limit** measured including model loading?
> 3. Can we `pip install` from PyPI on the training VM during the event, or only via request?
>
> Thank you,
> <NAME>, <ROLE>, <EMAIL>

---

## Why each package (internal; don't send)

| Package | Use | Priority |
|---|---|---|
| lightgbm, xgboost, catboost (GPU) | The Phase 1 workhorse family. Blends beat single models by ~+0.0015 | must |
| polars, pyarrow, duckdb | Fast loading and joins on unknown data; parquet | must |
| scikit-learn, scipy | Metrics, splits, sparse matrices. Probably present already ("common data-science packages"), but asked for safety | must |
| faiss-gpu | Retrieval over the whole catalogue (§3.2) | high |
| implicit | ALS / BPR baselines for recommendation (the challenge title mentions sequential recommendation) | high |
| onnxruntime-gpu, onnx | Faster, dependency-light inference under the time limit | high |
| optuna | HPO, if time allows | medium |
| numba | Fast custom features and the anytime wrapper's helpers | medium |
| RAPIDS (cudf, cuml) | GPU dataframes. Large install and CUDA-version sensitive; nice to have | low |

**Not requested:** torch and tensorflow (provided), numpy and pandas (provided).

## Risks to note on the cheat sheet
- **CUDA 13.0 is new.** Several of these ship wheels built against CUDA 12 (they usually run on a newer driver, but
  this is **UNVERIFIED** for this VM). If a GPU build fails, fall back to CPU (lightgbm / xgboost CPU are fine at
  Phase 1 data scales) and don't spend round time fixing builds.
- **The inference VM may not match the training VM.** Our toolkit needs only numpy for the anytime wrapper and the
  gate. Keep each submission's dependencies minimal and listed (`requirements_used.txt` per round).
