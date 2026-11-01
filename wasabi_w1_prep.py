#!/usr/bin/env python3
"""loop-wasabi W1: build the r7 real-data frame (data/r7_real/r7_prep.npz, r7_eval.npz) by running
docs/R5_LOOP/diag/r7_prep.py with WORLD=real (histories, SVD init at C4, evaluator features, static exposure
coordinates on label-free pre-C4 slates + each val user's own first val slate)."""
import os, sys, runpy
os.environ['WORLD'] = 'real'
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'R5_LOOP', 'diag'); sys.path.insert(0, D)
runpy.run_path(os.path.join(D, 'r7_prep.py'), run_name='__main__')
