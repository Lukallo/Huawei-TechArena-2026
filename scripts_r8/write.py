# Apply val-fitted weights to eval: probit(rank(B176_ev)) + sum w z(col_ev); write rank-based CSV in pool ev_rowid order + val score.
import sys, json, csv, numpy as np
sys.path.insert(0, r"C:\Users\ADARSH~1\AppData\Local\Temp\claude\C--Users-Adarsh-Arun-Downloads-Huawei-TechArena-2026\a6c77f79-2658-4c67-a075-9306edae804d\scratchpad\bg")
from common import auc, probit_rank, zc, load, S, REPO
from scipy.stats import rankdata
D = REPO + r"\data"
res = json.load(open(sys.argv[1])); W = res["full_val_weights"]; TAG = sys.argv[2] if len(sys.argv) > 2 else "r8_b176_riders"
files = {"L1_g20tb": (D + r"\fable2_g20tb_va.npy", D + r"\fable2_g20tb_ev_poolorder.npy"),
         "L22_seg20": (S + r"\r8\L22_seg20_va_rebuild.npy", S + r"\r8\L22_seg20_ev_poolorder.npy")}
y, _, _ = load()
P = np.load(S + r"\pool\pool_r6_rg.npz", allow_pickle=True); er = P["ev_rowid"].astype(str)
E = np.load(D + r"\eval.npz", allow_pickle=True); ix = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}
perm = np.array([ix[r] for r in er])
bv = probit_rank(np.load(D + r"\dl_b176\box3_B176_va.npy").astype(np.float64))
be = probit_rank(np.load(D + r"\dl_b176\box3_B176_ev.npy").astype(np.float64)[perm])  # box3 ev is in eval.npz order
sv, se = bv.copy(), be.copy()
for n, w in W.items():
    zv, ze = zc(np.load(files[n][0])), zc(np.load(files[n][1]))
    sv += w * zv; se += w * ze
    print(n, "w", w, "corr(z, base) va %.4f ev %.4f" % (np.corrcoef(zv, bv)[0, 1], np.corrcoef(ze, be)[0, 1]))
print("val AUC base %.6f  riders %.6f" % (auc(y, bv), auc(y, sv)))
np.save(D + "\\" + TAG + "_va.npy", sv.astype(np.float32))
np.save(D + "\\" + TAG + "_ev_poolorder.npy", se.astype(np.float32))
p = rankdata(se) / (len(se) + 1)
out = REPO + "\\submission_" + TAG + ".csv"
with open(out, "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["rowid", "predicted_probability"])
    for r, v in zip(er, p): wr.writerow([r, "%.8f" % v])
from scipy.stats import spearmanr
print("spearman ev riders vs B176 ev %.6f" % spearmanr(se, be).correlation, "rows", len(p))
