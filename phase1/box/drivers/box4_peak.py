#!/usr/bin/env python3
"""Stand-in for `/usr/bin/time -v` (absent on box4): run a command, then print its peak RSS (largest descendant) to stderr."""
import resource, subprocess, sys, time
t = time.time(); rc = subprocess.call(sys.argv[1:])
kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
print(f"\tMaximum resident set size (kbytes): {kb}\n\tElapsed (wall clock) seconds: {time.time()-t:.0f}\n\tExit status: {rc}", file=sys.stderr)
sys.exit(rc)
