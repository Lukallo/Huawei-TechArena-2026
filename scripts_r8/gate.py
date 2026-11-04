# Gate riders over B176 as offsets probit(rank(base)) + sum w_k z(col_k); weights by grid search on training folds (coordinate, sequential).
import sys, json, numpy as np
sys.path.insert(0, r"C:\Users\ADARSH~1\AppData\Local\Temp\claude\C--Users-Adarsh-Arun-Downloads-Huawei-TechArena-2026\a6c77f79-2658-4c67-a075-9306edae804d\scratchpad\bg")
from common import auc, probit_rank, zc, folds, fitw, load, S, REPO
y, ev, evi = load()
D = REPO + r"\data"
b = probit_rank(np.load(D + r"\dl_b176\box3_B176_va.npy").astype(np.float64))
print("B176 val AUC", round(auc(y, b), 6), flush=True)
cols = [("L1_g20tb", D + r"\fable2_g20tb_va.npy"), ("L22_seg20", S + r"\r8\L22_seg20_va_rebuild.npy")]
if len(sys.argv) > 1: cols = cols[:int(sys.argv[1])]
Z = [zc(np.load(f)) for _, f in cols]
res = {"base_auc": auc(y, b), "steps": []}
fold_w = {n: [] for n, _ in cols}
prev_te = {}  # (seed,k) -> previous cumulative score on test rows
for j, (name, _) in enumerate(cols):
    inc, cum, ws = [], [], []
    for seed in (0, 1):
        fo = folds(evi, seed)
        for k in range(4):
            te = np.where(fo == k)[0]; tr = np.where(fo != k)[0]
            # refit all weights up to j on train folds, sequentially (each given the earlier ones)
            off = np.zeros(len(y)); wl = []
            for i in range(j + 1):
                w = fitw(y, b + off, Z[i], tr); wl.append(w); off = off + w * Z[i]
            prev = np.zeros(len(y))
            for i in range(j):
                prev = prev + wl[i] * Z[i]
            a0 = auc(y[te], b[te]); ap = auc(y[te], b[te] + prev[te]); a1 = auc(y[te], b[te] + off[te])
            inc.append(a1 - ap); cum.append(a1 - a0); ws.append(wl)
    inc = np.array(inc); cum = np.array(cum)
    step = {"col": name, "inc": inc.tolist(), "cum": cum.tolist(), "inc_mean": inc.mean(), "inc_pos": int((inc > 0).sum()),
            "cum_mean": cum.mean(), "cum_pos": int((cum > 0).sum()), "weights": ws}
    res["steps"].append(step)
    print(f"+{name}: inc mean {inc.mean():+.7f} pos {int((inc>0).sum())}/8 | cum mean {cum.mean():+.7f} pos {int((cum>0).sum())}/8", flush=True)
    print("   inc", np.round(inc * 1e6, 1).tolist(), " w(last)", [round(w[-1], 4) for w in ws], flush=True)
# full-val weights (same sequential grid on all rows)
off = np.zeros(len(y)); wf = []
for i in range(len(cols)):
    w = fitw(y, b + off, Z[i], np.arange(len(y))); wf.append(w); off = off + w * Z[i]
res["full_val_weights"] = dict(zip([n for n, _ in cols], wf)); res["full_val_auc"] = auc(y, b + off)
print("full-val weights", res["full_val_weights"], "val AUC", round(res["full_val_auc"], 6))
json.dump(res, open(S + r"\r8\gate_%d.json" % len(cols), "w"), indent=1)
