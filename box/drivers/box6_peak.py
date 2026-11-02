#!/usr/bin/env python3
"""box6: run a command, then print wall time and peak RSS (max over the process and all waited descendants)."""
import resource, subprocess, sys, time
t = time.time(); r = subprocess.call(sys.argv[1:])
gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
print(f"[box6_peak] exit {r}  wall {time.time()-t:.0f}s  peak RSS {gb:.1f} GB  cmd {' '.join(sys.argv[1:])[:120]}", flush=True)
sys.exit(r)
