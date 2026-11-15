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

import os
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
    # VENUE_TRAIN_DAYS (build time only): lane A's GBDT window. Default 3.0 (offer.py). A large value (e.g. 99) forces the
    # "short" user-fold regime that round 1 used, if the 8-day "standard" regime checks worse (phase2/appeal/DECIDE_R2.md).
    kw = {}
    td = os.environ.get("VENUE_TRAIN_DAYS", "").strip()
    if td:
        kw["train_days"] = float(td)
        print(f"[venue_offer] VENUE_TRAIN_DAYS={kw['train_days']:g}", flush=True)
    # VENUE_SHORT_FIXED (build time only): N > 0 = in the short regime, train the GBDT on every row with N trees and no
    # early stopping (the early-stop slice is the most recent 25 % of the feedback). Unset / 0 = unchanged.
    sf = os.environ.get("VENUE_SHORT_FIXED", "").strip()
    if sf and int(sf) > 0:
        kw["short_fixed_rounds"] = int(sf)
        print(f"[venue_offer] VENUE_SHORT_FIXED={kw['short_fixed_rounds']}", flush=True)
    # VENUE_GBDT_OBJECTIVE (build time only, Q6): "lambdarank" = R1, lane A's GBDT ranked within events. Unset = binary.
    go = os.environ.get("VENUE_GBDT_OBJECTIVE", "").strip()
    if go and go != "binary":
        kw["gbdt_objective"] = go
        print(f"[venue_offer] VENUE_GBDT_OBJECTIVE={go}", flush=True)
    return offer.OfferModel(max_rounds=max_rounds, device=device, seed=seed, **kw).fit(rows)


NATIVE_FILES = ("model_meta.json", "model_state.npz")      # plus model_gbdt_<k>.txt / .json / .cbm per booster
_NATIVE_CLASSES = {"offer.OfferModel", "offer.NewItemScorer"}   # the only objects load_native will rebuild


def _encode(o, arrays, boosters, path):
    """Python object -> JSON-able spec; numpy arrays go to `arrays`, GBDT boosters to `boosters` (native files)."""
    if o is None or isinstance(o, (bool, int, float, str)):
        return {"v": o}
    if isinstance(o, np.generic):
        return {"v": o.item()}
    if isinstance(o, np.ndarray):
        if o.dtype == object:
            raise TypeError(f"export_native: object array at {path} (not native)")
        k = f"a{len(arrays)}"
        arrays[k] = o
        return {"nd": k}
    if isinstance(o, tuple):
        return {"tuple": [_encode(x, arrays, boosters, f"{path}[{i}]") for i, x in enumerate(o)]}
    if isinstance(o, list):
        return {"list": [_encode(x, arrays, boosters, f"{path}[{i}]") for i, x in enumerate(o)]}
    if isinstance(o, dict):
        items = []
        for k, v in o.items():
            if not isinstance(k, (str, int)):
                raise TypeError(f"export_native: dict key {k!r} at {path}")
            items.append([k, _encode(v, arrays, boosters, f"{path}.{k}")])
        return {"dict": items}
    mod = type(o).__module__
    name = f"{mod.split('.')[-1]}.{type(o).__name__}"
    for prefix, lib, ext in (("lightgbm", "lgb", "txt"), ("xgboost", "xgb", "json"), ("catboost", "cat", "cbm")):
        if mod.startswith(prefix):
            k = f"model_gbdt_{len(boosters)}.{ext}"
            boosters.append((k, lib, o))
            return {"booster": k, "lib": lib}
    if name in _NATIVE_CLASSES:
        d = o.__getstate__() if type(o).__dict__.get("__getstate__") else dict(vars(o))
        return {"obj": name, "attrs": _encode(d, arrays, boosters, path)}
    if callable(o):
        raise TypeError(f"export_native: a function at {path} cannot be stored natively (set it to None)")
    raise TypeError(f"export_native: cannot store {type(o).__module__}.{type(o).__name__} at {path} natively")


def export_native(m, d):
    """Any lane A OfferModel (scorer v1 or v2, incl. the new-item scorer, typed heads and seed bags) -> native files
    in folder d: model_meta.json (structure, settings, scalars), model_state.npz (every numpy array; loaded with
    allow_pickle=False) and one native file per GBDT booster (LightGBM .txt, XGBoost .json, CatBoost .cbm).
    No pickle anywhere; load_native rebuilds only whitelisted classes. Raises TypeError on anything not native."""
    import json
    import os
    arrays, boosters = {}, []
    spec = _encode(m, arrays, boosters, "model")
    np.savez(os.path.join(d, "model_state.npz"), **arrays)
    for k, lib, b in boosters:
        p = os.path.join(d, k)
        if lib == "cat":
            b.save_model(p, format="cbm")
        else:
            b.save_model(p)
    with open(os.path.join(d, "model_meta.json"), "w") as f:
        json.dump({"format": "venue-native-2", "spec": spec}, f)


def _decode(s, arrays, d):
    import importlib
    import os
    if "v" in s:
        return s["v"]
    if "nd" in s:
        return arrays[s["nd"]]
    if "tuple" in s:
        return tuple(_decode(x, arrays, d) for x in s["tuple"])
    if "list" in s:
        return [_decode(x, arrays, d) for x in s["list"]]
    if "dict" in s:
        return {k: _decode(v, arrays, d) for k, v in s["dict"]}
    if "booster" in s:
        p = os.path.join(d, s["booster"])
        if s["lib"] == "lgb":
            import lightgbm as lgb
            return lgb.Booster(model_file=p)
        if s["lib"] == "xgb":
            import xgboost as xgb
            b = xgb.Booster()
            b.load_model(p)
            return b
        from catboost import CatBoost
        return CatBoost().load_model(p, format="cbm")
    if "obj" in s:
        if s["obj"] not in _NATIVE_CLASSES:
            raise ValueError(f"load_native: class {s['obj']} is not whitelisted")
        mod, cls = s["obj"].split(".")
        C = getattr(importlib.import_module(mod), cls)
        o = C.__new__(C)
        attrs = _decode(s["attrs"], arrays, d)
        if C.__dict__.get("__setstate__"):
            o.__setstate__(attrs)
        else:
            o.__dict__.update(attrs)
        return o
    raise ValueError(f"load_native: unknown spec {list(s)}")


def load_native(d):
    import json
    import os
    meta = json.load(open(os.path.join(d, "model_meta.json")))
    if meta.get("format") != "venue-native-2":
        raise ValueError(f"{d}/model_meta.json: unknown format {meta.get('format')!r} (rebuild the bundle)")
    with np.load(os.path.join(d, "model_state.npz"), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return _decode(meta["spec"], arrays, d)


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
