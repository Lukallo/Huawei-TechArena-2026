"""A − B on round-3 cuts: both-on h2h + lower bound, user bootstrap 500, crc32 halves.  h2h_r3.py A B CUT_DIR..."""
import sys, zlib, numpy as np, pandas as pd
A, B = sys.argv[1], sys.argv[2]
L = pd.read_parquet("/home/user/ta/data/r3lab/phase-2-round-3-labels.GAME.parquet").astype({"itemID": str, "user_id": str, "event_id": str})
def boot(d, users, n=500):
    uu, inv = np.unique(users, return_inverse=True); s = np.bincount(inv, d); c = np.bincount(inv); r = np.random.default_rng(0)
    return d.mean(), np.std([(w * s).sum() / (w * c).sum() for w in (r.poisson(1.0, len(uu)) for _ in range(n))])
pool = []
for cut in sys.argv[3:]:
    x = pd.read_parquet(f"{cut}/x_pred.parquet").astype({"rowid": str, "user_id": str}); x = x[~x.duplicated(["user_id", "timestamp"], keep=False)]
    for r in (A, B): x = x.merge(pd.read_csv(f"{cut}/{r}.csv", dtype=str).rename(columns={"itemID": r}), on="rowid")
    e = L.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]].merge(x, on=["user_id", "timestamp"])
    S = L.merge(e[["event_id", "rowid"]], on="event_id"); on = set(zip(S.rowid, S.itemID))
    R = e.set_index("rowid"); R["win"] = S[S.clicked == 1].drop_duplicates("rowid").set_index("rowid").itemID; R = R[R.win.notna()]
    both = np.array([(i, a) in on and (i, b) in on and a != b for i, a, b in zip(R.index, R[A], R[B])]); H = R[both].copy()
    H["d"] = (H[A] == H.win).astype(float) - (H[B] == H.win).astype(float); H["half"] = [zlib.crc32(u.encode()) & 1 for u in H.user_id]
    m, s = boot(H.d.to_numpy(), H.user_id.to_numpy()) if len(H) else (np.nan, np.nan)
    lb, lbs = boot(((R[A] == R.win).astype(float) - (R[B] == R.win).astype(float)).to_numpy(), R.user_id.to_numpy())
    print(f"{cut.split('/')[-1]}: picks differ {(R[A] != R[B]).mean():.2%} of clicked rows; both-on h2h {A}-{B} {100*m:+.1f} ({100*s:.1f}) z {m/s:+.1f} n {len(H):,} "
          f"halves {100*H.d[H.half==0].mean():+.1f}/{100*H.d[H.half==1].mean():+.1f} | LB {100*lb:+.2f} ({100*lbs:.2f})", flush=True)
    pool.append(H)
P = pd.concat(pool); m, s = boot(P.d.to_numpy(), P.user_id.to_numpy())
print(f"pooled both-on h2h {A}-{B} {100*m:+.1f} ({100*s:.1f}) z {m/s:+.1f} n {len(P):,} halves {100*P.d[P.half==0].mean():+.1f}/{100*P.d[P.half==1].mean():+.1f}")
