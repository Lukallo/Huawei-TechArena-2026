#!/usr/bin/env python3
"""Average W6 predictive p over seed runs and write std(logit p): python wolf_avg.py OUT.npy RAW1 RAW2 ... (raw = w6_raw_*.npz.npy)"""
import sys, numpy as np
p = np.mean([np.load(f)[0].astype(np.float64) for f in sys.argv[2:]], 0); l = np.log(p + 1e-9) - np.log(1 - p + 1e-9)
np.save(sys.argv[1], ((l - l.mean()) / l.std()).astype(np.float32)); print(sys.argv[1], len(p), len(sys.argv) - 2, 'runs')
