"""Stand-in for /usr/bin/time -v (not installed in this container): run a command, print its peak RSS (max over
children, ru_maxrss) and wall time to stderr, exit with its code.  python3 fm_peak.py cmd args..."""
import resource, subprocess, sys, time
t = time.time(); rc = subprocess.call(sys.argv[1:])
print(f"fm_peak: Maximum resident set size {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1048576:.2f} GB, "
      f"wall {time.time()-t:.0f}s, exit {rc}", file=sys.stderr, flush=True)
sys.exit(rc)
