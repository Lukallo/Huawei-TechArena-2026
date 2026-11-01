"""loop-wasabi box helper: run a command, then print its peak RSS (Linux getrusage of the child; n/a elsewhere).
  python box/peak.py [-C DIR] cmd args...      exit code = the command's
"""
import subprocess
import sys

a = sys.argv[1:]; cwd = None
if a[:1] == ["-C"]:
    cwd, a = a[1], a[2:]
rc = subprocess.call(a, cwd=cwd)
try:
    import resource
    gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20  # KB on Linux
    print(f"PEAK rc={rc} peak_rss_gb={gb:.2f}", flush=True)
except ImportError:
    print(f"PEAK rc={rc} peak_rss_gb=n/a", flush=True)
sys.exit(rc)
