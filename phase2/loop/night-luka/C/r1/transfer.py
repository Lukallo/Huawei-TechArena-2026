"""Q3: knobs chosen on round-1 labels vs their round-2 result. Run after C/r1/sweep finished.
python transfer.py > transfer.txt"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hitlib import load, diff_se
HERE = os.path.dirname(os.path.abspath(__file__))
S = "C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad"
cf = json.load(open(f"{HERE}/configs.json")); names = list(cf)
def r2path(n):
    p = f"{S}/r4dry/p_{n}.csv"
    return p if os.path.exists(p) else f"{S}/sweep_r2/p_{n}.csv"
def stats(inp, lab, preds):
    c, H, nm = load(inp, lab, preds)
    D = H - H[:, [0]]; u = pd.factorize(c.user_id)[0]; U = u.max() + 1; day = c.day.to_numpy(); half = c.half.to_numpy()
    def G(m):
        g = np.zeros((U, D.shape[1])); np.add.at(g, u[m], D[m]); return g, m.sum()
    d, se = diff_se(*G(np.ones(len(c), bool)))
    h0 = diff_se(*G(half == 0))[0]; h1 = diff_se(*G(half == 1))[0]
    e = diff_se(*G(day <= 1))[0]; l = diff_se(*G(day >= 2))[0]
    return pd.DataFrame({"d": d, "se": se, "h0": h0, "h1": h1, "early": e, "late": l, "hit": H.mean(0) * 100}, index=nm), c
t1, c1 = stats("C:/Users/luka/Documents/Huawei/phase-2-round-1-input", "C:/Users/luka/Documents/Huawei/phase-2-round-1-labels.csv",
               {n: f"{HERE}/sweep/p_{n}.csv" for n in names})
t2, c2 = stats("C:/Users/luka/Documents/Huawei/phase-2-round-2-input", "C:/Users/luka/Documents/Huawei/phase-2-round-2-labels.csv",
               {n: r2path(n) for n in names})
print(f"round 1 clicked rows {len(c1)} (new-user {int(c1.new.sum())}); round 2 {len(c2)}")
print(f"ref realised: r1 {t1.hit.iloc[0]:.2f}  r2 {t2.hit.iloc[0]:.2f}")
T = t1.add_prefix("r1_").join(t2[["d", "se"]].add_prefix("r2_"))
pd.set_option("display.width", 200); print(T.round(2).to_string())
k = T.index[1:]
near = [i for i in k if abs(T.at[i, "r2_d"]) < 1 and abs(T.at[i, "r1_d"]) < 1.5]
print("\ncorr r1_d vs r2_d, all non-ref:", round(np.corrcoef(T.loc[k, "r1_d"], T.loc[k, "r2_d"])[0, 1], 3),
      " near-ref:", round(np.corrcoef(T.loc[near, "r1_d"], T.loc[near, "r2_d"])[0, 1], 3), f"(n={len(near)})")
print("sign agreement (non-ref, |r1_d|>0.05):", f"{(np.sign(T.loc[k,'r1_d'])==np.sign(T.loc[k,'r2_d']))[T.loc[k,'r1_d'].abs()>0.05].mean()*100:.0f}%")
w = T.loc[k, "r1_d"].idxmax(); print(f"\nr1 argmax: {w} r1 {T.at[w,'r1_d']:+.2f} ({T.at[w,'r1_se']:.2f}) -> r2 {T.at[w,'r2_d']:+.2f} ({T.at[w,'r2_se']:.2f})")
for z in (2.0, 2.5, 3.0):
    ok = [i for i in k if T.at[i, "r1_d"] > z * T.at[i, "r1_se"] and T.at[i, "r1_h0"] > 0 and T.at[i, "r1_h1"] > 0]
    print(f"r1 rule {z}SE+halves passes: " + (", ".join(f"{i} r1 {T.at[i,'r1_d']:+.2f} -> r2 {T.at[i,'r2_d']:+.2f}" for i in ok) or "none"))
    ok2 = [i for i in ok if T.at[i, "r1_early"] > 0 and T.at[i, "r1_late"] > 0]
    print(f"   + early/late both > 0: " + (", ".join(ok2) or "none"))
