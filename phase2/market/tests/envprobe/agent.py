"""Test agent: prints the thread-cap environment it was started with (test_market.py section 12), offers nothing."""
import os

print(" ".join(f"{k}={os.environ.get(k)}" for k in ("N_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                      "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS",
                                                      "RAYON_NUM_THREADS", "_RJEM_MALLOC_CONF")), flush=True)
