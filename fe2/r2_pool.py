import sys, numpy as np
sys.path.insert(0, "fe2"); from r2_gate import run
for nm in sys.argv[2:]:
    a, b = np.load(f"data/r8/d6/{nm}_va.npy"), np.load(f"data/r8/d6/{nm}_d6.npy")
    if len(a) != 479090 or len(b) != 351380: print(nm, "shape", a.shape, b.shape); continue
    line = run("POOL " + nm, a, b, sys.argv[1]); open("fe2/r2_results.txt", "a").write(line + "\n")
