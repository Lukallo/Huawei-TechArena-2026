"""Thread caps for the sweep / eval drivers and the agents they start. Standard library only: import it BEFORE numpy,
polars or lightgbm, because polars (rayon) and the BLAS libraries size their thread pools once, at import.
muthur, 9 Nov: with only N_THREADS/OMP_NUM_THREADS set, each of 46 sweep workers ran 134 threads (load 160)."""
import os
import sys

THREAD_VARS = ("N_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS",
               "RAYON_NUM_THREADS")


def cap_threads(n):
    """Cap every pool (LightGBM via N_THREADS/OMP, BLAS, polars/rayon) at n for this process's later imports and for
    every child it starts (spawned workers and agent subprocesses inherit os.environ)."""
    for k in THREAD_VARS:
        os.environ[k] = str(int(n))


def early_threads(default=None):
    """--threads N from sys.argv, read before argparse (and before the heavy imports)."""
    a = sys.argv
    for i, x in enumerate(a):
        if x == "--threads" and i + 1 < len(a):
            return a[i + 1]
        if x.startswith("--threads="):
            return x.split("=", 1)[1]
    return default
