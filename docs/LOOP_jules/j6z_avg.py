#!/usr/bin/env python3
"""Average a J6z arm over IS seeds. usage: python j6z_avg.py OUTD TAG MODE NSEED KIND OUT.npy
KIND=share: within-event-demeaned log of the seed-mean share (jclraw_*), std   (arms A, B)
KIND=p11:   std log of the seed-mean 11-way p (jc11raw_*), NOT demeaned      (arm C)"""
import sys, numpy as np
d, tag, mode, ns, kind, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
pre = 'jclraw' if kind == 'share' else 'jc11raw'
S = np.mean([np.load(f'{d}/{pre}_{tag}{"" if s == 0 else f"_s{s}"}_{mode}.npy').astype(np.float64) for s in range(ns)], 0).reshape(-1, 10)
l = np.log(S + 1e-12)
if kind == 'share': l = l - l.mean(1, keepdims=True)
l = l.ravel(); np.save(out, ((l - l.mean()) / l.std()).astype(np.float32)); print('saved', out, len(l))
