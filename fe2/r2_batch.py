import sys, numpy as np
sys.path.insert(0, "fe2"); from r2_gate import run
for nm in sys.argv[1:]:
    line = run(nm, np.load(f"fe2/cols/{nm}_va.npy"), np.load(f"fe2/cols/{nm}_d6.npy"))
    open("fe2/r2_results.txt", "a").write(line + "\n")
