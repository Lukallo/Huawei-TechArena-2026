"""Shared loader for area C: per-clicked-row hit matrix for a set of prediction CSVs on a round's labels.
Same join as r3prep/score_round.py (labels events -> x_pred on (user_id, timestamp), clicked rows only)."""
import hashlib, numpy as np, pandas as pd

def load(inp, labf, preds):
    """preds: dict name -> csv path. Returns (c, H, names): c = clicked-row frame (user_id, day, half, new),
    H = float array rows x configs (1 = our item == clicked item)."""
    lab = pd.read_csv(labf, dtype={"timestamp": np.int64})
    x = pd.read_csv(f"{inp}/x_pred.csv", dtype={"timestamp": np.int64})
    seen = set(pd.read_csv(f"{inp}/feedback_long.csv", usecols=["user_id"]).user_id)
    ev = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first"), clicked=("clicked", "max"))
    ck = lab[lab.clicked == 1][["event_id", "itemID"]].rename(columns={"itemID": "ci"})
    ev = ev.reset_index().merge(ck, on="event_id", how="left").merge(x, on=["user_id", "timestamp"], how="inner")
    c = ev[ev.clicked == 1].reset_index(drop=True)
    c["new"] = ~c.user_id.isin(seen)
    t0 = x.timestamp.min() // 86400 * 86400          # midnight UTC of the round's first day
    c["day"] = ((c.timestamp - t0) // 86400).astype(int)
    c["half"] = c.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2)
    names = list(preds)
    H = np.zeros((len(c), len(names)))
    for j, n in enumerate(names):
        p = pd.read_csv(preds[n], dtype=str).set_index("rowid").itemID
        H[:, j] = (c.rowid.map(p) == c.ci).to_numpy(float)
    return c, H, names

def user_sums(c, H, mask=None):
    """Per-user sums of hits restricted to mask; returns (uid codes array, sums [U x K], counts [U])."""
    u = pd.factorize(c.user_id)[0]
    if mask is None: mask = np.ones(len(c), bool)
    U = u.max() + 1
    S = np.zeros((U, H.shape[1])); np.add.at(S, u[mask], H[mask])
    n = np.bincount(u[mask], minlength=U).astype(float)
    return u, S, n

def diff_se(G, N):
    """G: per-user summed paired differences [U x K] (users with 0 rows contribute 0), N = total rows.
    Returns diff (pts) and cluster SE (pts) = what a user bootstrap gives."""
    d = G.sum(0) / N * 100
    U = G.shape[0]
    se = np.sqrt(U) * G.std(0) / N * 100
    return d, se
