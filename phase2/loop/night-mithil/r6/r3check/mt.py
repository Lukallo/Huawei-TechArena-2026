import resource, subprocess, sys, time
t = time.time(); rc = subprocess.call(sys.argv[1:])
print(f"MT elapsed {time.time()-t:.1f}s peak_rss {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024/1024:.2f} GB rc {rc}", file=sys.stderr)
sys.exit(rc)
