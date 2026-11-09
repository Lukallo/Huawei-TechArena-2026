#!/usr/bin/env python3
"""--d / --layers / --maxlen budget table: measure CPU seconds per epoch, scale to the H100 with the measured anchor.

    python phase2/sasrec/budget.py --data SYNTH_DIR [--anchor-data SYNTH30K_DIR] [--threads 2]

Anchor (FACT, toolkit/gpu_smoke/RESULTS.md): H100 fp32, d 64, 2 layers, maxlen 50, bs 32, sampled loss, make_synth
30k users / 20k items: 7 s/epoch. With --anchor-data we time the same config on CPU at that scale to get the
CPU/GPU ratio R. Every other row is timed on SYNTH_DIR (one epoch), scaled to 30k users by the chunk-count ratio, and
divided by R. That assumes the GPU speed-up is the same for every config: at bs 32 the GPU is launch-bound, so for
larger d / maxlen the real GPU speed-up is larger and these are UPPER bounds (ESTIMATES, not measured on a GPU).
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
GPU_ANCHOR_S = 7.0          # s/epoch, H100 fp32, d64 L2 maxlen50 bs32, 30k users / 20k items (gpu_smoke run 1)

CONFIGS = [  # (d, layers, maxlen, skips, loss, bs)
    (32, 2, 50, 0, "sampled", 32), (64, 2, 50, 0, "sampled", 32), (64, 2, 50, 0, "full", 32),
    (128, 2, 50, 0, "sampled", 32), (64, 4, 50, 0, "sampled", 32), (64, 2, 100, 0, "sampled", 32),
    (64, 2, 100, 1, "full", 32), (64, 2, 200, 1, "full", 32), (128, 4, 200, 1, "full", 32),
    (128, 4, 200, 1, "full", 256),
]


def epoch_time(S, seq, d, layers, bs, loss):
    import torch
    t = time.perf_counter()
    m = S.fit(seq, epochs=1, d=d, layers=layers, bs=bs, loss=loss, lr=2e-3 * (bs / 32) ** 0.5, verbose=False,
              dev=torch.device("cpu"))
    return time.perf_counter() - t, S.n_params(m)


def main():
    import polars as pl
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--anchor-data", default=None)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import sasrec as S
    df = pl.read_csv(os.path.join(a.data, "train.csv"), infer_schema_length=50_000)
    big = pl.read_csv(os.path.join(a.anchor_data, "train.csv"), infer_schema_length=50_000) if a.anchor_data else None
    R = None
    if big is not None:
        seqb = S.build_sequences(big, maxlen=50, verbose=False)
        tb, pb = epoch_time(S, seqb, 64, 2, 32, "sampled")
        R = tb / GPU_ANCHOR_S
        print(f"anchor on CPU ({a.threads} threads): d64 L2 maxlen50 bs32 sampled, {len(seqb['tok']):,} chunks, "
              f"{pb:,} params: {tb:.1f} s/epoch vs H100 {GPU_ANCHOR_S} s -> R = {R:.1f}", flush=True)
    seqs, chunks_big = {}, {}
    print("| d | layers | maxlen | skips | loss | bs | params (2k items) | CPU s/epoch 3k users (measured) | "
          "H100 s/epoch 30k users / 20k items (ESTIMATE) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for d, L, ml, sk, loss, bs in CONFIGS:
        if (ml, sk) not in seqs:
            seqs[(ml, sk)] = S.build_sequences(df, maxlen=ml, skips=sk, verbose=False)
            if big is not None:
                chunks_big[(ml, sk)] = len(S.build_sequences(big, maxlen=ml, skips=sk, verbose=False)["tok"])
        seq = seqs[(ml, sk)]
        t, p = epoch_time(S, seq, d, L, bs, loss)
        est = "n/a"
        if R:
            scale = chunks_big[(ml, sk)] / len(seq["tok"])
            est = f"~{t * scale / R:.0f}"
        print(f"| {d} | {L} | {ml} | {sk} | {loss} | {bs} | {p:,} | {t:.1f} | {est} |", flush=True)


if __name__ == "__main__":
    main()
