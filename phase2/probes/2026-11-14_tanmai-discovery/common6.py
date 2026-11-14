"""Shared harness for discovery run 6 (Tanmai). Splits, held-out clicked slates, lane A fit, metrics, user bootstrap.
History = prepare.py market history of round 1 (dense ids): C:/Users/hjsri/AppData/Local/Temp/m1/history.parquet
Splits: 'A' = last 20% of clicked events by time held out (the #69 split); 'B' = fit 6-7 Jan, test 8 Jan.
"""
import os, sys
import numpy as np
import polars as pl

REPO = "C:/Users/hjsri/Huawei-TechArena-2026"
for p in ("phase2/offer", "venue/agents", ""):
    sys.path.insert(0, os.path.join(REPO, p))
import two_pass  # noqa
import venue_offer  # noqa
import offer  # noqa

HIST = "C:/Users/hjsri/AppData/Local/Temp/m1/history.parquet"
DAY = 86400


def load():
    h = pl.read_parquet(HIST).sort(["timestamp", "event_id", "item_id"])
    return h


def split(h, name):
    ts = h["timestamp"].to_numpy()
    ev = h.group_by("event_id", maintain_order=True).agg(pl.col("timestamp").first(), pl.col("clicked").sum())
    if name == "A":
        et = ev.filter(pl.col("clicked") > 0)["timestamp"].to_numpy()
        return float(np.quantile(et, 0.8)), None
    # day boundaries: data are 6-8 Jan; take the start of the last calendar day (UTC)
    t0 = int(ts.min())
    d0 = (t0 // DAY) * DAY
    if name == "B":
        return float(d0 + 2 * DAY), None
    if name == "C":                         # fit 6 Jan -> test 7 Jan
        return float(d0 + DAY), float(d0 + 2 * DAY)
    raise ValueError(name)


def heldout(h, t_cut, t_end=None, need_hist=True):
    """Held-out clicked slates in [t_cut, t_end): cand (n,S) -1 padded, cpos, users, ts, H (last-20 clicks before the
    cut AND before the event), hs histories for lane A."""
    u, i, ts, y = (h[c].to_numpy() for c in ("user_id", "item_id", "timestamp", "clicked"))
    ev = h.group_by("event_id", maintain_order=True).agg(
        pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("item_id"), pl.col("clicked"))
    ev = ev.filter(pl.col("clicked").list.sum() > 0)
    S = int(ev["item_id"].list.len().max())
    cand = np.full((ev.height, S), -1, np.int64)
    cpos = np.zeros(ev.height, np.int64)
    for r, (its, cl) in enumerate(zip(ev["item_id"].to_list(), ev["clicked"].to_list())):
        cand[r, :len(its)] = its
        cpos[r] = int(np.argmax(cl))
    eu, et = ev["user_id"].to_numpy(), ev["timestamp"].to_numpy()
    c = (y == 1) & (ts < t_cut)
    cu, ci, ct = u[c], i[c], ts[c]
    H = two_pass.histories(eu, et, cu, ct, ci)
    keep = et >= t_cut
    if t_end is not None:
        keep &= et < t_end
    if need_hist:
        keep &= (H >= 0).any(1)
    cand, cpos, H, eu, et = cand[keep], cpos[keep], H[keep], eu[keep], et[keep]
    hts = hist_ts(eu, et, cu, ct)
    hs = [[(int(it), int(t), 1) for it, t in zip(row[row >= 0], tt)] for row, tt in zip(H, hts)]
    return dict(cand=cand, cpos=cpos, users=eu, ts=et, H=H, hs=hs)


def hist_ts(ev_user, ev_ts, cu, ct):
    o = np.lexsort((ct, cu))
    cu, ct = cu[o], ct[o]
    out = []
    starts = np.searchsorted(cu, ev_user, "left")
    for e in range(len(ev_user)):
        s = starts[e]
        b = s + np.searchsorted(ct[s:np.searchsorted(cu, ev_user[e], "right")], ev_ts[e], "left")
        out.append(ct[max(s, b - two_pass.HL):b])
    return out


def item_stats(h, t_cut, prior=20.0, w=None):
    i, ts, y = (h[c].to_numpy() for c in ("item_id", "timestamp", "clicked"))
    n_items = int(i.max()) + 1
    pre = ts < t_cut
    ww = np.ones(len(i)) if w is None else w
    clk = np.bincount(i[pre & (y == 1)], weights=ww[pre & (y == 1)], minlength=n_items).astype(float)
    imp = np.bincount(i[pre], weights=ww[pre], minlength=n_items).astype(float)
    ctr = (clk + prior * clk.sum() / imp.sum()) / (imp + prior)
    return clk, imp, ctr


def pick(cand, v):
    return np.where(cand >= 0, v[np.maximum(cand, 0)], -np.inf)


def top_hit(z, cpos, seed=0):
    rng = np.random.default_rng(seed)
    z = np.where(np.isfinite(z), z, -np.inf) + rng.random(z.shape) * 1e-9
    return (z.argmax(1) == cpos).astype(float)


def slate_auc(z, cpos, cand):
    n, S = z.shape
    zc = z[np.arange(n), cpos][:, None]
    ok = (cand >= 0)
    ok[np.arange(n), cpos] = False
    win = ((zc > z) + 0.5 * (zc == z)) * ok
    return np.where(ok.sum(1) > 0, win.sum(1) / np.maximum(ok.sum(1), 1), np.nan)


def boot(users, cols, n=300, seed=0):
    rng = np.random.default_rng(seed)
    uu, inv = np.unique(users, return_inverse=True)
    cols = [np.nan_to_num(c) for c in cols]
    sums = np.stack([np.bincount(inv, weights=c, minlength=len(uu)) for c in cols], 1)
    cnt = np.bincount(inv, minlength=len(uu))
    out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))
        out.append((w[:, None] * sums).sum(0) / (w * cnt).sum())
    return np.std(out, axis=0)


def fit_laneA(h, t_cut, **kw):
    """venue_offer.fit_model on events before t_cut, or OfferModel(**kw) on the same Rows when kw given."""
    hf = h.filter(pl.col("timestamp") < t_cut)
    n_items = int(h["item_id"].max()) + 1
    if not kw:
        return venue_offer.fit_model(hf, [], n_items)
    # same Rows building as venue_offer.fit_model
    import offer as O
    captured = {}
    orig = O.OfferModel.fit

    def grab(self, rows, t_end=None):
        captured["rows"] = rows
        return self
    O.OfferModel.fit = grab
    try:
        venue_offer.fit_model(hf, [], n_items)
    finally:
        O.OfferModel.fit = orig
    base = dict(max_rounds=3000, device="cpu", seed=0)
    base.update(kw)
    return O.OfferModel(**base).fit(captured["rows"])


def report(name, d, hits, users):
    se = boot(users, [hits[k] for k in hits])
    return se
