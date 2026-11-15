# VM and scoring machine: H100 GPU available (Luka, 15 Nov 10:50)

**GPU confirmed on the venue VM, and the scoring machine has the same one.** Checked by Luka on the VM at 10:50:
- `nvidia-smi`: **NVIDIA H100 80GB HBM3**, driver 580.173.02 (CUDA 13.0), idle, 0 MiB used.
- `nvcc`: CUDA compilation tools **12.8** (V12.8.93).
- Torch venv `/opt/techarena/venvs/torch/bin/python` (or `source /opt/techarena/bin/activate-torch`): **torch 2.11.0+cu128, `torch.cuda.is_available()` True, 1 device**.
- Organisers' README (`organisers_README.md` lines 3, 21, 87): **"Your latest ZIP runs once on a scoring machine (same H100, same Python environments...)"**, with 16 vCPU and 160 GB RAM for your run, no network, 240 s.

**What this means for code:**
- `predict` can train on the GPU at predict time within 240 s. Use `dev = "cuda" if torch.cuda.is_available() else "cpu"` so it still runs on laptops.
- Preinstalled on the scoring machine (README line 139-140): lightgbm 4.7 (check its GPU build before relying on `device="gpu"`), catboost 1.2 (`task_type="GPU"`), **implicit 0.7** (GPU ALS/BPR), **faiss-gpu 1.15**, duckdb 2.0, optuna 5.0, transformers 5.22, accelerate, safetensors. **Nothing else.** A package you `pip install` on the VM is NOT on the scoring machine.
- `environment.txt` in the zip: `torch` (default) or `tensorflow`.
- VM jobs for training or benchmarking go to #159 (template there). Say `PYTHON: torch` and that it uses the GPU.
- Round 3 still closes 13:00. Anything GPU-based must beat the anchor on the round-3 harness (`phase2/r3new/h3/`, branch `luka/r3-newmodel`) before it ships.
