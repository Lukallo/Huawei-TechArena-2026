import os, sys, itertools, hashlib, importlib.util, numpy as np, pandas as pd
bpath, inp, lab, base = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("b", bpath); B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
x = pd.read_parquet(inp + "/x_pred.parquet").astype({"rowid": str}); t0 = x.timestamp.min()
L = pd.read_csv(lab) if lab.endswith((".csv", ".gz")) else pd.read_parquet(lab); L = L[L.timestamp >= t0]
ck = L[L.clicked == 1][["user_id", "timestamp", "itemID"]].rename(columns={"itemID": "won"}).drop_duplicates(["user_id", "timestamp"])
m = x.merge(ck, on=["user_id", "timestamp"])
pa = pd.read_csv(base, dtype=str); m = m.merge(pa.rename(columns={"itemID": "a"}), on="rowid")
m["half"] = [int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in m.user_id]
res = []
for mn, de, km in itertools.product([1, 3, 5, 10], [0, 0.05, 0.1, 0.2], [1, 4]):
    os.environ.update(EB_MIN_N=str(mn), EB_DELTA=str(de), EB_KMULT=str(km))
    ov = B.adjust(inp, pa.copy(), 1e12)
    b = m.a.copy(); mp = dict(zip(ov.rowid.astype(str), ov.itemID.astype(str))); b = m.rowid.map(mp).fillna(m.a)
    d = (b == m.won).astype(float) - (m.a == m.won).astype(float)
    row = dict(min_n=mn, delta=de, kmult=km, changed=int((b != m.a).sum()))
    for h in (0, 1):
        s = m.half == h; dd = d[s]; g = pd.DataFrame({"u": m.user_id[s], "d": dd}).groupby("u").d.agg(["sum", "count"]).to_numpy()
        r = np.random.default_rng(h); bs = [g[i, 0].sum() / g[i, 1].sum() for i in [r.integers(0, len(g), len(g)) for _ in range(300)]]
        row[f"h{h}"] = 100 * dd.mean(); row[f"h{h}_se"] = 100 * np.std(bs)
    res.append(row)
R = pd.DataFrame(res).sort_values("h0", ascending=False)
print(R.round(3).head(12).to_string(index=False))
best = R.iloc[0]; print(f"\nCHOSEN on half 0: min_n {best.min_n} delta {best.delta} kmult {best.kmult} -> half-1 {best.h1:+.3f} +- {best.h1_se:.3f} pts (z {best.h1 / best.h1_se:.1f}), changed clicked rows {best.changed}")
