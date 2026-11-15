"""LB share as in #162: over clicked game slates matched to x_pred rows, win = our pick is the clicked item (off-slate = 0)."""
import sys, hashlib, numpy as np, pandas as pd
inp, lab, A, B = sys.argv[1:5]
x = pd.read_parquet(inp + "/x_pred.parquet").astype({"rowid": str}); t0 = x.timestamp.min()
L = pd.read_csv(lab) if lab.endswith((".csv", ".gz")) else pd.read_parquet(lab)
L = L[L.timestamp >= t0]
ck = L[L.clicked == 1][["user_id", "timestamp", "itemID"]].rename(columns={"itemID": "won"})
ev = L.groupby(["user_id", "timestamp"]).size().rename("ni").reset_index()
m = x.merge(ev, on=["user_id", "timestamp"]).merge(ck, on=["user_id", "timestamp"], how="left")
print(f"x_pred {len(x)}  matched slates {len(m)}  clicked {m.won.notna().sum()}")
m = m[m.won.notna()]
pa = pd.read_csv(A, dtype=str).rename(columns={"itemID": "a"}); pb = pd.read_csv(B, dtype=str).rename(columns={"itemID": "b"})
m = m.merge(pa, on="rowid").merge(pb, on="rowid"); m["wa"] = (m.a == m.won).astype(float); m["wb"] = (m.b == m.won).astype(float)
g = m.groupby("user_id")[["wa", "wb"]].agg(["sum", "count"]); S = g.xs("sum", axis=1, level=1).to_numpy(); C = g[("wa", "count")].to_numpy()
r = np.random.default_rng(0); bs = []
for _ in range(500):
    i = r.integers(0, len(S), len(S)); bs.append((S[i, 1].sum() - S[i, 0].sum()) / C[i].sum())
d = (S[:, 1].sum() - S[:, 0].sum()) / C.sum(); se = np.std(bs)
h = np.array([int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in g.index]); hv = [(S[h == q, 1].sum() - S[h == q, 0].sum()) / C[h == q].sum() for q in (0, 1)]
dif = m[m.a != m.b]
print(f"LB A {S[:, 0].sum() / C.sum():.4f}  B {S[:, 1].sum() / C.sum():.4f}  B-A {100 * d:+.2f} +- {100 * se:.2f} pts (z {d / se:.1f})  halves {100 * hv[0]:+.2f}/{100 * hv[1]:+.2f}")
print(f"clicked rows where picks differ {len(dif)}: A wins {int(dif.wa.sum())}, B wins {int(dif.wb.sum())}")
