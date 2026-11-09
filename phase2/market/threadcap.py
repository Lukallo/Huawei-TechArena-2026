"""Thread caps for the sweep / eval drivers and the agents they start. Standard library only: import it BEFORE numpy,
polars or lightgbm, because polars (rayon) and the BLAS libraries size their thread pools once, at import.
muthur, 9 Nov: with only N_THREADS/OMP_NUM_THREADS set, each of 46 sweep workers ran 134 threads (load 160)."""
import os
import sys

THREAD_VARS = ("N_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS",
               "RAYON_NUM_THREADS")
# polars' jemalloc starts one background thread per CPU unless told not to (venue finding, 9 Nov)
JEMALLOC = ("_RJEM_MALLOC_CONF", "background_thread:false")


def cap_env(n):
    """The env entries that cap a process at n threads (for subprocess env dicts)."""
    return {**{k: str(int(n)) for k in THREAD_VARS}, JEMALLOC[0]: JEMALLOC[1]}


def cap_threads(n):
    """Cap every pool (LightGBM via N_THREADS/OMP, BLAS, polars/rayon) at n for this process's later imports and for
    every child it starts (spawned workers and agent subprocesses inherit os.environ)."""
    os.environ.update(cap_env(n))


def early_threads(default=None):
    """--threads N from sys.argv, read before argparse (and before the heavy imports)."""
    a = sys.argv
    for i, x in enumerate(a):
        if x == "--threads" and i + 1 < len(a):
            return a[i + 1]
        if x.startswith("--threads="):
            return x.split("=", 1)[1]
    return default
