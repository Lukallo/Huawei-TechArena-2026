"""Additivity on d6: base2 = probit(rank(d6base)) + w*z(L22 col) (w by full-d6 grid), then gate our column over base2."""
import sys, numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score as A
sys.path.insert(0, "fe2"); from r2_gate import gate, W
t = np.load("data/train.npz"); r6 = np.load("data/r8/d6/box5_d6_rows.npy"); y6 = t["r_click"][r6].astype(int); e6 = t["r_ev"][r6]
b6 = np.load("data/r8/d6/lev2_d6base_v3.npy").astype(float); pb = norm.ppf((rankdata(b6) - .5) / len(b6))
L = np.load(f"data/r8/d6/{sys.argv[1]}_d6.npy").astype(float); zl = (L - L.mean()) / L.std()
ws = np.linspace(0, .15, 16); w = ws[int(np.argmax([A(y6, pb + v * zl) for v in ws]))]; b2 = pb + w * zl
print("L22 w", w, "AUC", round(A(y6, b6), 5), "->", round(A(y6, b2), 5))
for nm in sys.argv[2:]:
    c = np.load(f"fe2/cols/{nm}_d6.npy"); line = f"{nm} over d6base+{sys.argv[1]} (rider) d6 {gate(y6, b2, c, e6, None, 'rider')}"
    print(line, flush=True); open("fe2/r2_results.txt", "a").write(line + "\n")
