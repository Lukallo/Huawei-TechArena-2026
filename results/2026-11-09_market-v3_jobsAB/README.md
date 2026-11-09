# market-v3 jobs A + B on muthur, 9 Nov 2026

Requested by marsellus (ops #4, 14:57). Run on muthur at `marsellus/market-v3` **6b5496a2** (the commit posted after review), not the f53b71df named in the job post.
- **A**: `sweep.py --grid {R,C,B} --seeds 0..5 --workers 46 --threads 1 --users 2000 --items 1000 --n-req 1000`.
  Restarted 15:52 with `POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1` (oversubscription); the cache resumed.
- **B**: `eval_policies.py` (seeds 0,1,2) and `sweep.py --grid R` (seeds 0,1,2) on the real converted worlds
  `public_conv/<w>_M` (adapters @ 3dab7b27, **before the leak fix in 41b9ef93**; see the B2 re-run).
- The `compete: mode` grep for the old divergence bug matched **no lines**.
- The rc= lines in muthur's logs for these jobs were meaningless ($? taken inside "$(date) …"). The results come from the output files.

Files: `sweep_full/SWEEP_{R,C,B}.md`, `real_v3/SWEEP_real_<w>.md`, `real_v3/eval_policies_<w>.txt` (last 32 lines of each log), `MD5SUMS` (rows.parquet and SWEEP.md on muthur).
