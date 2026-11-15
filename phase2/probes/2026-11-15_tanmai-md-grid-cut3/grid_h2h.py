"""Day-3 cut: L1 vs shipped MDW5 vs two neighbours, both-on head-to-head (the team's rule for cut replays).
python grid_h2h.py SOLUTION_PY CUT_DIR LABELS_CSV"""
import sys, time, json, importlib.util, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
SOL, D, LAB = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("sol", SOL); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
W0, W1 = json.load(open(f"{D}/round_config.json"))["window"]
lab = pd.read_csv(LAB, dtype={"event_id": str, "user_id": str, "itemID": str}); lab = lab[(lab.timestamp >= W0) & (lab.timestamp < W1)]
slate = lab.groupby("event_id").itemID.apply(set)
ev = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first")).reset_index()
ev["won"] = ev.event_id.map(lab[lab.clicked == 1].drop_duplicates("event_id").set_index("event_id").itemID)
x = pd.read_parquet(f"{D}/x_pred.parquet"); x["rowid"] = x.rowid.astype(str); x["user_id"] = x.user_id.astype(str)
x = x[~x.duplicated(["user_id", "timestamp"], keep=False)]
m = x.merge(ev, on=["user_id", "timestamp"], how="inner").drop_duplicates("rowid"); m = m[m.won.notna()].copy()
won = m.won.values; sl = m.event_id.map(slate).values
users = m.user_id.values; uu, inv = np.unique(users, return_inverse=True)
BW = [np.bincount(np.random.default_rng(7 + b).integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for b in range(300)]
half = (pd.util.hash_array(users.astype(object)) % 2).astype(bool)
print(f"cut window {W0}-{W1}; clicked rows matched {len(m):,}; users {len(uu):,}", flush=True)
BASE = {"COLD_RULE": "clicks", "BURNT_SKIP": 0, "REPEAT_RECLICKED": 0}
MD = dict(BASE, WARM_RULE="missdecay", warm_early_h=36.0, warm_early_m=0.2, warm_early_d=0.1, NU_WINDOW_DAYS=5.0)
cfgs = {"L1": BASE, "MDW5 shipped (m.1 d.1)": dict(MD, warm_m=0.1, warm_d=0.1), "m.05 d.1": dict(MD, warm_m=0.05, warm_d=0.1), "m.1 d0": dict(MD, warm_m=0.1, warm_d=0.0)}
H, ON, PK = {}, {}, {}
for k, ch in cfgs.items():
    s = dict(sol.SETTINGS); s.update(ch); t = time.time()
    p = sol._picks(D, s).set_index("rowid").itemID; p.index = p.index.astype(str); pk = m.rowid.map(p).values
    PK[k] = pk; H[k] = (pk == won).astype(float); ON[k] = np.array([q in ss for q, ss in zip(pk, sl)], float)
    print(f"  {k:<24} lower bound {H[k].mean():.4f}  on-slate {ON[k].mean():.3f}  ({time.time()-t:.0f}s)", flush=True)
def h2h(a, b):
    both = (ON[a] == 1) & (ON[b] == 1) & (PK[a] != PK[b]); d = (H[a] - H[b])[both]
    if both.sum() == 0: return "n 0"
    s = np.std([(w[both] * d).sum() / max(w[both].sum(), 1) for w in BW]); hb = half[both]
    return f"{100*d.mean():+.2f} ± {100*s:.2f} (z {d.mean()/max(s,1e-9):+.1f}) n {both.sum():,}; halves {100*d[hb].mean():+.2f}/{100*d[~hb].mean():+.2f}; A wins {100*H[a][both].mean():.1f} vs B {100*H[b][both].mean():.1f}"
print("\nboth-on head-to-head (both picks on the pooled slate and different): mean(win A - win B), pts")
for a in cfgs:
    if a != "L1": print(f"  {a:<24} vs L1: {h2h(a, 'L1')}")
ref = "MDW5 shipped (m.1 d.1)"
for a in ("m.05 d.1", "m.1 d0"):
    print(f"  {a:<24} vs shipped: {h2h(a, ref)}")
off = (ON[ref] == 0); print(f"\nshipped MDW5 off-slate rows {off.sum():,} ({off.mean():.1%}): on those, L1 wins {100*H['L1'][off].mean():.1f}% (L1 on-slate there {ON['L1'][off].mean():.3f})")
