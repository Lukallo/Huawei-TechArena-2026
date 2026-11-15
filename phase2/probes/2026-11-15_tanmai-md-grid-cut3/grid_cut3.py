"""missdecay m/d grid on the day-3 cut (history = round-3 logging + game days 0-2; scored on game days 3-4).
python grid_cut3.py SOLUTION_PY CUT_DIR LABELS_CSV"""
import sys, time, importlib.util, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
SOL, D, LAB = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("sol", SOL); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
import json; W0, W1 = json.load(open(f"{D}/round_config.json"))["window"]
lab = pd.read_csv(LAB, dtype={"event_id": str, "user_id": str, "itemID": str}); lab = lab[(lab.timestamp >= W0) & (lab.timestamp < W1)]
slate = lab.groupby("event_id").itemID.apply(set)
ev = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first")).reset_index()
ev["won"] = ev.event_id.map(lab[lab.clicked == 1].drop_duplicates("event_id").set_index("event_id").itemID)
x = pd.read_parquet(f"{D}/x_pred.parquet"); x["rowid"] = x.rowid.astype(str); x["user_id"] = x.user_id.astype(str)
x = x[~x.duplicated(["user_id", "timestamp"], keep=False)]
m = x.merge(ev, on=["user_id", "timestamp"], how="inner").drop_duplicates("rowid"); m = m[m.won.notna()].copy()
won = m.won.values; sl = m.slate = m.event_id.map(slate)
users = m.user_id.values; uu, inv = np.unique(users, return_inverse=True)
BW = [np.bincount(np.random.default_rng(7 + b).integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for b in range(300)]
se = lambda v: np.std([(w * v).sum() / w.sum() for w in BW]); half = (pd.util.hash_array(users.astype(object)) % 2).astype(bool)
print(f"cut window {W0}-{W1}; x_pred rows {len(x):,}; clicked rows matched {len(m):,}; users {len(uu):,}", flush=True)
BASE = {"COLD_RULE": "clicks", "BURNT_SKIP": 0, "REPEAT_RECLICKED": 0}
MD = dict(BASE, WARM_RULE="missdecay", warm_early_h=36.0, warm_early_m=0.2, warm_early_d=0.1, NU_WINDOW_DAYS=5.0)
cfgs = {"L1": BASE, "MDW5 (m.1 d.1, shipped)": dict(MD, warm_m=0.1, warm_d=0.1)}
for mm, dd in ((0.05, 0.1), (0.2, 0.1), (0.1, 0.0), (0.1, 0.3), (0.2, 0.0), (0.35, 0.1)):
    cfgs[f"m{mm} d{dd}"] = dict(MD, warm_m=mm, warm_d=dd)
H, ON = {}, {}
for k, ch in cfgs.items():
    s = dict(sol.SETTINGS); s.update(ch); t = time.time()
    p = sol._picks(D, s).set_index("rowid").itemID; p.index = p.index.astype(str); pk = m.rowid.map(p).values
    H[k] = (pk == won).astype(float); ON[k] = np.array([q in ss for q, ss in zip(pk, sl.values)], float)
    print(f"  {k:<26} lower bound {H[k].mean():.4f} ± {se(H[k]):.4f}  on-slate {ON[k].mean():.3f}  ({time.time()-t:.0f}s)", flush=True)
ref = "MDW5 (m.1 d.1, shipped)"
print(f"\nvs shipped MDW5 (lower bound diff, pts; both-on h2h on rows where picks differ and both on slate):")
for k in cfgs:
    if k == ref: continue
    d = H[k] - H[ref]; both = (ON[k] == 1) & (ON[ref] == 1) & (d != 0) | ((ON[k] == 1) & (ON[ref] == 1) & (d == 0) & False)
    diff_rows = int((H[k] != H[ref]).sum())
    print(f"  {k:<26} {100*d.mean():+.2f} ± {100*se(d):.2f} (z {d.mean()/max(se(d),1e-9):+.1f}); halves {100*d[half].mean():+.2f}/{100*d[~half].mean():+.2f}; rows where outcome differs {diff_rows:,}")
