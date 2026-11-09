"""Helpers for the venue submissions (copied next to agent.py by venue/build.py, so a submission is self-contained).

  fit_model(hist, req, n_items)   lane A OfferModel fitted on a market history.parquet (same row building as
                                  phase2/market/agents/laneA/agent.py)
  histories(req)                  requests.jsonl dicts -> INTERFACE histories [(item, ts, 1), ...]
  rival_prob(model, hs, cand)     P(some rival offers cand[u, j]): offerlib's heuristic categories, computed from the
                                  OfferModel's own tables (no dense item x item matrix, so it scales past 20k items)
  calib_fit(p, y) / calib_apply   Platt or isotonic map from raw score to P(response = 1), numpy only
Only numpy / polars / the copied offer.py are needed at inference.
"""
from __future__ import annotations

import numpy as np

HEUR = {"last": 0.6, "recent5": 0.15, "pop10": 0.25, "co5": 0.15}   # same prior as offerlib.HEUR


def histories(req):
    return [[(int(i), int(t), 1) for i, t in zip(q["history_item_ids"], q["history_timestamps"])] for q in req]


def fit_model(hist, req, n_items, max_rounds=3000, device="cpu", seed=0):
    """OfferModel on a market history (event_id, user_id, item_id, timestamp, clicked). As-of click histories are
    rebuilt from the history's own clicks (warm-up clicks are not visible there)."""
    import polars as pl
    import offer
    hist = hist.sort(["timestamp", "event_id", "item_id"])
    ev = hist.group_by("event_id", maintain_order=True).agg(pl.col("user_id").first(), pl.col("timestamp").first())
    emap = {e: k for k, e in enumerate(ev["event_id"].to_list())}
    ev_user = ev["user_id"].to_numpy()
    ev_ts = ev["timestamp"].to_numpy()
    cl = hist.filter(pl.col("clicked") == 1)
    cmap = dict(zip(cl["event_id"].to_list(), cl["item_id"].to_list()))
    clk, hi, ht, ptr = {}, [], [], [0]
    for e, u, t in zip(ev["event_id"].to_list(), ev_user, ev_ts):
        h = clk.get(u, [])[-20:]
        hi += [x[0] for x in h]
        ht += [x[1] for x in h]
        ptr.append(len(hi))
        if e in cmap:
            clk.setdefault(u, []).append((cmap[e], int(t)))
    max_u = int(ev_user.max())
    if req:
        max_u = max(max_u, max(int(q["user_id"]) for q in req))
    rows = offer.Rows(np.array([emap[e] for e in hist["event_id"].to_list()]), hist["item_id"].to_numpy(),
                      hist["clicked"].to_numpy().astype(np.int8), ev_user, ev_ts, np.array(ptr),
                      np.array(hi, np.int64), np.array(ht, np.int64), max_u + 1, n_items)
    return offer.OfferModel(max_rounds=max_rounds, device=device, seed=seed).fit(rows)


NATIVE_FILES = ("model_meta.json", "model_state.npz", "model_gbdt.txt", "model_gbdt.meta")


def export_native(m, d):
    """OfferModel -> native files in folder d (no pickle): LightGBM text model (toolkit.gbdt.save), numpy arrays in
    an npz (allow_pickle=False on load), and a JSON of the settings. Paths are relative to d."""
    import json
    import os

    from toolkit import gbdt
    st = {k: v for k, v in m.st.items() if isinstance(v, np.ndarray) and not k.startswith("_")}
    np.savez(os.path.join(d, "model_state.npz"), **st)
    gbdt.save(m.gbdt, os.path.join(d, "model_gbdt"))
    meta = {"cfg": m.cfg, "gbdt_params": m.gbdt_params, "device": m.device, "max_rounds": m.max_rounds,
            "features": m.features, "n_items": int(m.n_items), "st_n_items": int(m.st["n_items"]),
            "best_iter": int(m.gbdt[2]), "lib": m.gbdt[0]}
    with open(os.path.join(d, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def load_native(d):
    import json
    import os

    import offer
    from toolkit import gbdt
    meta = json.load(open(os.path.join(d, "model_meta.json")))
    m = offer.OfferModel.__new__(offer.OfferModel)
    m.cfg, m.gbdt_params, m.device = meta["cfg"], meta["gbdt_params"], meta["device"]
    m.max_rounds, m.features, m.n_items = meta["max_rounds"], meta["features"], meta["n_items"]
    with np.load(os.path.join(d, "model_state.npz"), allow_pickle=False) as z:
        m.st = {k: z[k] for k in z.files}
    m.st["n_items"] = meta["st_n_items"]
    m.gbdt = gbdt.load(os.path.join(d, "model_gbdt"))
    return m


def rival_prob(model, hs, cand, rates=None):
    rates = rates or HEUR
    r = np.array([rates[k] for k in HEUR])
    pop10 = model.st["pop_order"][:10]
    nb = model.st["nb"]
    out = np.zeros(cand.shape)
    for i, h in enumerate(hs):
        c = cand[i]
        h = [x[0] for x in h if 0 <= x[0] < model.n_items]
        C = np.zeros((len(c), 4), bool)
        if h:
            C[:, 0] = c == h[-1]
            C[:, 1] = np.isin(c, h[-5:]) & ~C[:, 0]
            co = nb[h[-3:], :5].ravel()
            C[:, 3] = np.isin(c, co[co >= 0])
        C[:, 2] = np.isin(c, pop10)
        out[i] = 1.0 - np.prod(np.where(C, 1.0 - r[None, :], 1.0), 1)
    return out


# ------------------------------------------------------------------ calibration (red-team item 5)

def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _platt(z, y, ridge=1e-3):
    w = np.zeros(2)
    X = np.stack([z, np.ones_like(z)], 1)
    for _ in range(50):
        q = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (y - q) - ridge * w
        H = -(X.T * (q * (1 - q))) @ X - ridge * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def _pav(x, y):
    """Isotonic (non-decreasing) fit by pool-adjacent-violators -> knots (x, y) for np.interp."""
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o].astype(float)
    vals, wts, xs = [], [], []
    for xi, yi in zip(x, y):
        vals.append(yi); wts.append(1.0); xs.append([xi, xi])
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            w = wts[-2] + wts[-1]
            lo = xs[-2][0]
            hi = xs[-1][1]
            vals[-2:], wts[-2:], xs[-2:] = [v], [w], [[lo, hi]]
    kx, ky = [], []
    for v, (lo, hi) in zip(vals, xs):
        kx += [lo, hi]
        ky += [v, v]
    return np.array(kx), np.clip(np.array(ky), 1e-4, 1 - 1e-4)


def calib_apply(c, p):
    p = np.asarray(p, float)
    fin = np.isfinite(p)
    pp = np.where(fin, p, 0.5)
    if c["method"] == "platt":
        q = 1 / (1 + np.exp(-(c["a"] * _logit(pp) + c["b"])))
    elif c["method"] == "isotonic":
        q = np.interp(pp, c["x"], c["y"])
    else:
        q = pp
    return np.where(fin, q, -np.inf)


def _logloss(q, y):
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())


def ece(q, y, bins=10):
    """Expected calibration error over equal-count bins."""
    o = np.argsort(q)
    parts = np.array_split(o, bins)
    return float(sum(len(b) * abs(q[b].mean() - y[b].mean()) for b in parts if len(b)) / len(q))


def _fit_one(method, p, y):
    if method == "platt":
        a, b = _platt(_logit(p), y)
        return {"method": "platt", "a": float(a), "b": float(b)}
    x, yy = _pav(p, y)
    return {"method": "isotonic", "x": x.tolist(), "y": yy.tolist()}


def calib_fit(p, y, seed=0):
    """Choose Platt or isotonic by 2-fold cross-validated log loss (isotonic only with >= 200 rows; identity below 30
    rows or with a single class). Returns (calibrator dict, diagnostics dict)."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    diag = {"n": int(len(y)), "base_rate": float(y.mean()) if len(y) else None,
            "mean_raw_p": float(p.mean()) if len(p) else None}
    if len(y) < 30 or y.min() == y.max():
        diag["chosen"] = "identity (too few rows or one class)"
        return {"method": "identity"}, diag
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(y)) % 2
    methods = ["platt"] + (["isotonic"] if len(y) >= 200 else [])
    cv = {"raw": _logloss(p, y)}
    for mth in methods:
        q = np.zeros(len(y))
        for f in (0, 1):
            c = _fit_one(mth, p[fold != f], y[fold != f])
            q[fold == f] = calib_apply(c, p[fold == f])
        cv[mth] = _logloss(q, y)
    best = min(methods, key=lambda k: cv[k])
    c = _fit_one(best, p, y)
    diag.update(cv_logloss={k: round(v, 5) for k, v in cv.items()}, chosen=best,
                ece_raw=round(ece(p, y), 4), ece_fitted_in_sample=round(ece(calib_apply(c, p), y), 4))
    return c, diag
