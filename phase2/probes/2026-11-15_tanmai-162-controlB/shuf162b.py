"""#162 control B, corrected (PREREG.md): shuffled history, same cold rule.
python shuf162b.py SOLUTION_PY R2_INPUT_DIR R2_LABELS_CSV WORK_DIR"""
import sys, os, shutil, time, importlib.util
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
SOL, D, LAB, OUT = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("sol", SOL); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
W0, W1 = 1736812800, 1737244800
lab = pd.read_csv(LAB, dtype={"event_id": str, "user_id": str, "itemID": str})
lab = lab[(lab.timestamp >= W0) & (lab.timestamp < W1)]
ev = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first")).reset_index()
ev["won"] = ev.event_id.map(lab[lab.clicked == 1].set_index("event_id").itemID)
x = pd.read_parquet(f"{D}/x_pred.parquet"); x["rowid"] = x.rowid.astype(str); x["user_id"] = x.user_id.astype(str)
m = x.merge(ev, on=["user_id", "timestamp"], how="left").drop_duplicates("rowid")
m = m[m.won.notna()].copy(); won = m.won.values
L1 = {"COLD_RULE": "clicks", "BURNT_SKIP": 0, "REPEAT_RECLICKED": 0}
MDW5 = dict(L1, WARM_RULE="missdecay", warm_m=0.1, warm_d=0.1, warm_early_h=36.0, warm_early_m=0.2, warm_early_d=0.1,
            NU_WINDOW_DAYS=5.0)
cfgs = {"shipped": {}, "L1": L1, "MDW5": MDW5}
uu, inv = np.unique(m.user_id.values, return_inverse=True)
Wb = [np.bincount(np.random.default_rng(7 + b).integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for b in range(300)]
se = lambda v: np.std([(w * v).sum() / w.sum() for w in Wb])
fb = pd.read_parquet(f"{D}/feedback_long.parquet"); fu = fb.user_id.unique()
print(f"clicked round-2 rows matched: {len(m):,}; feedback users shuffled: {len(fu):,}", flush=True)
REAL = {"MDW5-L1": 8.86, "L1-shipped": 6.00}   # Mithil i162b result.out, same code + data
for seed in (101, 202):
    d = os.path.join(OUT, f"shuf{seed}"); os.makedirs(d, exist_ok=True)
    perm = dict(zip(fu, np.random.default_rng(seed).permutation(fu)))
    f2 = fb.copy(); f2["user_id"] = f2.user_id.map(perm); f2.to_parquet(f"{d}/feedback_long.parquet", index=False)
    for f in os.listdir(D):
        if not f.startswith("feedback") and os.path.isfile(os.path.join(D, f)): shutil.copy(os.path.join(D, f), d)
    print(f"== seed {seed}: {np.mean([perm[u] == u for u in fu]):.2%} of users keep their own history", flush=True)
    H = {}
    for k, ch in cfgs.items():
        s = dict(sol.SETTINGS); s.update(ch); t = time.time()
        p = sol._picks(d, s).set_index("rowid").itemID; p.index = p.index.astype(str)
        H[k] = (m.rowid.map(p).values == won).astype(float)
        print(f"   {k:<8} lower bound {H[k].mean():.4f} ({time.time() - t:.0f}s)", flush=True)
    for a, b, rule in (("MDW5", "L1", "B2a within +-1 pt"), ("L1", "shipped", "B2b within 1 pt of real")):
        v = H[a] - H[b]; dm = 100 * v.mean(); r = REAL[f"{a}-{b}"]
        ok = abs(dm) <= 1 if a == "MDW5" else abs(dm - r) <= 1
        print(f"   {a}-{b}: {dm:+.2f} +- {100 * se(v):.2f} pts (real {r:+.2f})  {rule}: {'OK' if ok else 'FAIL'}", flush=True)
