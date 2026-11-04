import sys, numpy as np
sys.path.insert(0, "fe2"); from r2_gate import gate, W
t = np.load("data/train.npz"); r6 = np.load("data/r8/d6/box5_d6_rows.npy"); y6 = t["r_click"][r6].astype(int); e6 = t["r_ev"][r6]
b6 = np.load("data/r8/d6/lev2_d6base_v3.npy").astype(float)
for nm in sys.argv[1:]:
    c = np.load(f"fe2/cols/{nm}_d6.npy"); line = f"{nm} (rider) d6 {gate(y6, b6, c, e6, None, 'rider')} | d6W {gate(y6, b6, c, e6, W['w_d6'], 'rider')}"
    print(line, flush=True); open("fe2/r2_results.txt", "a").write(line + "\n")
