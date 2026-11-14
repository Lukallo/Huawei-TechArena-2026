"""Shared state for the mode-2 error-map expansion. history = events < CUT, test = events in [CUT, END)."""
import collections, bisect
import numpy as np, polars as pl
R1 = 1736380800; DAY = 86400; END = 1736812800

def load(D, catp):
    fb = pl.read_parquet(f"{D}/feedback_long.parquet").with_columns(pl.col("timestamp").cast(pl.Int64))
    cat = pl.read_parquet(catp)
    vf = dict(zip(cat["itemID"].to_list(), cat["valid_from"].to_list())); vt = dict(zip(cat["itemID"].to_list(), cat["valid_to"].to_list()))
    ev = (fb.group_by("event_id").agg(pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("itemID").alias("items"),
          pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("clk")).sort(["timestamp", "event_id"]))
    return ev, vf, vt

def build(ev, vf, vt, cut, end=END, decay=0.95):
    valid = lambda it, t: it in vf and vf[it] <= t < vt[it]
    hist = ev.filter(pl.col("timestamp") < cut); test = ev.filter((pl.col("timestamp") >= cut) & (pl.col("timestamp") < end))
    U = collections.defaultdict(lambda: {"clk": [], "shown": collections.Counter(), "nev": 0, "npool": 0, "pool_clk": collections.Counter(),
                                         "pool_shown": collections.Counter(), "ev_ts": [], "pool_sizes": [], "nclk_pool": 0})
    item_wins = collections.Counter(); item_on = collections.Counter(); item_shown_pool = collections.Counter()
    for u, t, items, c in zip(hist["user_id"], hist["timestamp"], hist["items"], hist["clk"]):
        s = U[u]; s["nev"] += 1; s["ev_ts"].append(t)
        pooled = t >= R1
        if pooled: s["npool"] += 1; s["pool_sizes"].append(len(items))
        for it in items:
            s["shown"][it] += 1
            if pooled: s["pool_shown"][it] += 1; item_shown_pool[it] += 1
        if c is not None:
            s["clk"].append((t, c, s["nev"]))
            if pooled:
                s["pool_clk"][c] += 1; item_wins[c] += 1; s["nclk_pool"] += 1
                for it in set(items): item_on[it] += 1
    block = [i for i, _ in item_wins.most_common(50)]
    wrank = {it: k + 1 for k, (it, _) in enumerate(item_wins.most_common())}

    def cands(u, t):
        s = U.get(u)
        if s is None or not s["clk"]: return None
        cnt = collections.Counter(); last = {}; dec = collections.defaultdict(float); n = len(s["ev_ts"])
        for ts, it, k in s["clk"]:
            if valid(it, t):
                cnt[it] += 1; last[it] = ts; dec[it] += decay ** (n - k)    # k = 1-based event index of the click
        return (cnt, last, dec) if cnt else None

    rows = []
    for eid, u, t, items, c in zip(test["event_id"], test["user_id"], test["timestamp"], test["items"], test["clk"]):
        s = U.get(u); sl = set(items); cc = cands(u, t)
        d = dict(eid=eid, user=u, t=t, clicked=c is not None, c=c, size=len(sl), day=(t - R1) // DAY, items=list(sl))
        if s is None: d["cls"] = "cold: new user"
        elif not s["clk"]: d["cls"] = "cold: shown, never clicked"
        elif cc is None: d["cls"] = "warm: no valid past click"
        else: d["cls"] = "warm"
        d.update(nev=s["nev"] if s else 0, npool=s["npool"] if s else 0, nclk=len(s["clk"]) if s else 0,
                 nclk_pool=s["nclk_pool"] if s else 0, mean_pool_size=float(np.mean(s["pool_sizes"])) if s and s["pool_sizes"] else np.nan)
        if cc is not None:
            cnt, last, dec = cc
            order = sorted(cnt, key=lambda i: (cnt[i], last[i]), reverse=True)
            td = sorted(cnt, key=lambda i: (cnt[i], dec[i], last[i]), reverse=True)
            p = order[0]; p2 = order[1] if len(order) > 1 else None
            f = lambda it: dict(cnt=cnt[it], last=last[it], skips=s["shown"][it] - cnt[it], pshare=s["pool_shown"][it] / max(s["npool"], 1),
                                pclk=s["pool_clk"][it], gw=item_wins[it], gwr=wrank.get(it, 99999), on=it in sl)
            d.update(pick=p, p2=p2, order=order, td_pick=td[0], cnt=dict(cnt), f1=f(p), f2=f(p2) if p2 else None,
                     n_valid=len(order), top=cnt[p], margin=cnt[p] - (cnt[p2] if p2 else 0), skips=s["shown"][p] - cnt[p],
                     age=(cut - last[p]) / DAY, pool_share=s["pool_shown"][p] / max(s["npool"], 1), own_on=len(set(cnt) & sl),
                     wrank=(order.index(c) + 1) if c in cnt else 0, top_share=cnt[p] / len(s["clk"]))
        else:
            p = next((b for b in block if valid(b, t)), None)
            d.update(pick=p, td_pick=p, wrank=0)
        own = set(cc[0]) if cc else set()
        if c is not None:
            d["won"] = float(d["pick"] == c); d["on"] = float(d["pick"] in sl)
            d["wtype"] = "own past click" if c in own else ("blockbuster top2" if c in block[:2] else
                         ("user saw it, never clicked" if (s and s["shown"][c] > 0) else "new to user"))
        rows.append(d)
    return dict(rows=rows, U=U, block=block, item_wins=item_wins, item_on=item_on, item_shown_pool=item_shown_pool, wrank=wrank, valid=valid)

def cl_se(w, k, users):
    """user-clustered SE of sum(w)/sum(k) (delta method; matches a user bootstrap)."""
    import pandas as pd
    df = pd.DataFrame({"u": users, "w": w, "k": k}).groupby("u").sum()
    W, K = df.w.values, df.k.values; G = len(W)
    if G < 2 or K.sum() == 0: return float("nan")
    p = W.sum() / K.sum(); return float(np.sqrt(((W - p * K) ** 2).sum() * G / (G - 1)) / K.sum())

def boot_se(w, k, users, B=500, seed=0):
    import pandas as pd
    df = pd.DataFrame({"u": users, "w": w, "k": k}).groupby("u").sum(); W, K = df.w.values, df.k.values
    rng = np.random.default_rng(seed); G = len(W)
    return float(np.std([(lambda i: W[i].sum() / K[i].sum())(rng.integers(0, G, G)) for _ in range(B)]))
