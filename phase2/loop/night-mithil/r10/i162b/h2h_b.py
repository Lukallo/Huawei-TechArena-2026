"""MDE − L1 on a cut: both-on-slate h2h and lower-bound share (off-slate = 0), user bootstrap.  h2h.py CUT_DIR... """
import os; B = os.environ.get("B", "MDE")
import sys, numpy as np, pandas as pd
L = pd.read_csv("/home/user/ta/data/r2lab/phase-2-round-2-labels.csv", dtype={"itemID": str, "user_id": str})
def boot(d, users, B=500):
    uu, inv = np.unique(users, return_inverse=True); s = np.bincount(inv, d); c = np.bincount(inv); r = np.random.default_rng(0)
    bs = [(w * s).sum() / (w * c).sum() for w in (r.poisson(1.0, len(uu)) for _ in range(B))]
    return d.mean(), np.std(bs)
for cut in sys.argv[1:]:
    x = pd.read_parquet(f"{cut}/x_pred.parquet").astype({"rowid": str, "user_id": str})
    x = x[~x.duplicated(["user_id", "timestamp"], keep=False)]
    for r in ("L1", B):
        x = x.merge(pd.read_csv(f"{cut}/{r}.csv", dtype=str).rename(columns={"itemID": r}), on="rowid")
    e = L.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]].merge(x, on=["user_id", "timestamp"])
    S = L.merge(e[["event_id", "rowid"]], on="event_id").drop_duplicates(["rowid", "itemID"])
    on = set(zip(S.rowid, S.itemID)); win = S[S.clicked == 1].drop_duplicates("rowid").set_index("rowid").itemID
    R = e.set_index("rowid"); R["win"] = win; R = R[R.win.notna()]
    lb = {r: (R[r] == R.win).astype(float).to_numpy() for r in ("L1", B)}
    m, s = boot(lb[B] - lb["L1"], R.user_id.to_numpy())
    both = np.array([(i, a) in on and (i, b) in on and a != b for i, a, b in zip(R.index, R.L1, R[B])])
    H = R[both]; hm, hs = boot((H[B] == H.win).astype(float).to_numpy() - (H.L1 == H.win).astype(float).to_numpy(), H.user_id.to_numpy())
    print(f"{cut.split('/')[-1]:<7} clicked rows {len(R):6,}  differ {(R.L1 != R[B]).mean():5.1%}  lower-bound MDE-L1 {100*m:+5.2f} ({100*s:.2f}) z {m/s:+5.1f}"
          f"  | both-on h2h {100*hm:+5.1f} ({100*hs:.1f}) z {hm/hs:+5.1f} n {len(H):,}", flush=True)
