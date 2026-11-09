#!/usr/bin/env python3
"""Run a command and print its wall time and peak RSS (max over children) at the end: box5_rss.py CMD ARGS..."""
import resource, subprocess, sys, time
t = time.time(); rc = subprocess.call(sys.argv[1:])
gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024 ** 2
print(f"[box5_rss] rc={rc} wall={(time.time() - t) / 60:.1f}m peak_rss={gb:.2f}GB cmd={' '.join(sys.argv[1:])}", file=sys.stderr, flush=True)
sys.exit(rc)
