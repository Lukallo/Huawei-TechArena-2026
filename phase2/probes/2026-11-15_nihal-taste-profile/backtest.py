"""R4 policy backtest on round-3 labels (same population as R4).

History = feedback before the R3 window (exactly what the R3 model saw); targets = the picks inside the R3 window.
1) Fit a conditional logit over each clicked slate's displayed items (features below) on half the users.
2) On the other half, compare policies that pick ONE item per row from the user's valid past clicks:
   last (R3 ship), mode2 (most-clicked, tie -> recent), model (argmax of the logit over valid past clicks).
   Proxy hit = pick == the item the user clicked, over rows with a click (noisy, same bias for every rule).
3) Cold rows: compare popularity windows.
Writes work/r4/weights.json.
"""
import json
import zlib
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
W0, W1 = json.loads((ROOT / "phase-2-round-3-input/round_config.json").read_text())["window"]
FEATS = ["is_last", "is_second", "log_rec", "log_cnt", "log_age_h", "log_shows", "log_miss", "log_pop1", "log_pop5",
         "ctr_g", "log_left_h"]


def load():
    f = pl.scan_parquet(ROOT / "phase-2-round-4-input/feedback_long.parquet")  # == R3 labels
    rnd = f.filter((pl.col("timestamp") >= W0) & (pl.col("timestamp") < W1)).collect()
    hist = f.filter(pl.col("timestamp") < W0).collect()
    cat = pl.read_csv(ROOT / "phase-2-round-3-input/catalog.csv")
    return rnd, hist, cat


def hist_tables(hist, t_end):
    clk = hist.filter(pl.col("clicked") == 1)
    ui = clk.group_by("user_id", "itemID").agg(pl.len().alias("cnt"), pl.max("timestamp").alias("last_t"))
    ui = ui.with_columns(rec=pl.col("last_t").rank("ordinal", descending=True).over("user_id"))
    # shows and misses since last click
    sh = hist.join(ui.select("user_id", "itemID", "last_t"), on=["user_id", "itemID"], how="left")
    sh = sh.group_by("user_id", "itemID").agg(
        pl.len().alias("shows"),
        ((pl.col("timestamp") > pl.col("last_t")) & (pl.col("clicked") == 0)).sum().alias("miss"))
    ui = ui.join(sh, on=["user_id", "itemID"], how="left")
    g = hist.group_by("itemID").agg(pl.col("clicked").sum().alias("gc"), pl.len().alias("gs"))
    p1 = clk.filter(pl.col("timestamp") >= t_end - 86400).group_by("itemID").len().rename({"len": "pop1"})
    p5 = clk.filter(pl.col("timestamp") >= t_end - 5 * 86400).group_by("itemID").len().rename({"len": "pop5"})
    it = g.join(p1, on="itemID", how="left").join(p5, on="itemID", how="left").fill_null(0)
    it = it.with_columns(ctr_g=(pl.col("gc") + 3) / (pl.col("gs") + 30))
    shows_any = hist.group_by("user_id", "itemID").len().rename({"len": "shows_any"})
    return ui, it, shows_any


def featurize(df, ui, it, cat):
    x = df.join(ui, on=["user_id", "itemID"], how="left").join(it.select("itemID", "pop1", "pop5", "ctr_g"), on="itemID", how="left") \
          .join(cat, on="itemID", how="left")
    return x.with_columns(
        is_last=(pl.col("rec") == 1).fill_null(False).cast(pl.Float64),
        is_second=(pl.col("rec") == 2).fill_null(False).cast(pl.Float64),
        log_rec=pl.col("rec").log1p().fill_null(0.0),
        log_cnt=pl.col("cnt").log1p().fill_null(0.0),
        log_age_h=((pl.col("timestamp") - pl.col("last_t")) / 3600).clip(0).log1p().fill_null(0.0),
        log_shows=pl.col("shows").log1p().fill_null(0.0),
        log_miss=pl.col("miss").log1p().fill_null(0.0),
        log_pop1=pl.col("pop1").fill_null(0).log1p(),
        log_pop5=pl.col("pop5").fill_null(0).log1p(),
        ctr_g=pl.col("ctr_g").fill_null(0.1),
        log_left_h=((pl.col("valid_to") - pl.col("timestamp")) / 3600).clip(0).log1p().fill_null(0.0),
        in_hist=pl.col("cnt").is_not_null(),
    )


def fit_clogit(X, grp, y, iters=400, lr=0.05, l2=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1]); m = np.zeros_like(w); v = np.zeros_like(w)
    ng = grp.max() + 1
    for k in range(1, iters + 1):
        s = Z @ w
        mx = np.full(ng, -np.inf); np.maximum.at(mx, grp, s)
        e = np.exp(s - mx[grp]); den = np.bincount(grp, e, ng)
        p = e / den[grp]
        gr = Z.T @ (p - y) / ng + l2 * w
        m = 0.9 * m + 0.1 * gr; v = 0.999 * v + 0.001 * gr * gr
        w -= lr * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
    nll = -np.log(np.bincount(grp, p * y, ng) + 1e-12).mean()
    return w / sd, -(mu / sd) @ w, nll


def main():
    rnd, hist, cat = load()
    ui, it, _ = hist_tables(hist, W0)
    rnd = rnd.with_columns(test=pl.col("user_id").map_elements(lambda u: zlib.crc32(u.encode()) % 2 == 1, return_dtype=pl.Boolean))
    ev_click = rnd.group_by("event_id").agg(pl.col("clicked").sum().alias("nc")).filter(pl.col("nc") == 1)["event_id"]
    sl = featurize(rnd.filter(pl.col("event_id").is_in(ev_click.implode())), ui, it, cat)
    sl = sl.with_columns(grp=pl.col("event_id").rank("dense") - 1)
    out = {}
    for name, cols in [("full", FEATS), ("no_global", [c for c in FEATS if c not in ("log_pop1", "log_pop5", "ctr_g")])]:
        tr = sl.filter(~pl.col("test")).with_columns(grp=pl.col("event_id").rank("dense") - 1)
        X = tr.select(cols).to_numpy().astype(float)
        w, b, nll = fit_clogit(X, tr["grp"].to_numpy(), tr["clicked"].to_numpy().astype(float))
        out[name] = {"cols": cols, "w": w.tolist(), "train_nll": nll}
        print(name, "train nll", round(nll, 4), dict(zip(cols, np.round(w, 3))))

    # ---- policy comparison on test users: pick among the user's past clicks valid at row time ----
    te_rows = rnd.filter(pl.col("test")).group_by("event_id").agg(
        pl.first("user_id"), pl.first("timestamp"),
        pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("clicked_item"))
    warm = te_rows.join(ui.select("user_id", "itemID"), on="user_id", how="inner")  # candidates = past clicks
    warm = warm.join(cat, on="itemID", how="left").filter(
        (pl.col("valid_from") <= pl.col("timestamp")) & (pl.col("timestamp") < pl.col("valid_to")))
    warm = featurize(warm.drop("valid_from", "valid_to"), ui, it, cat)
    res = {}
    rules = {"last": -pl.col("rec").cast(pl.Float64), "mode2": pl.col("cnt").cast(pl.Float64) * 1e6 - pl.col("rec").cast(pl.Float64)}
    for name in out:
        w = np.array(out[name]["w"]); cols = out[name]["cols"]
        warm = warm.with_columns(pl.Series(f"s_{name}", warm.select(cols).to_numpy().astype(float) @ w))
        rules[f"model_{name}"] = pl.col(f"s_{name}")
    nclick = te_rows.filter(pl.col("clicked_item").is_not_null()).join(warm.select("event_id").unique(), on="event_id").height
    for rn, expr in rules.items():
        pick = warm.with_columns(sc=expr).sort("sc", descending=True).group_by("event_id").first()
        h = pick.filter(pl.col("clicked_item").is_not_null())
        hits = (h["itemID"] == h["clicked_item"]).sum()
        # bootstrap-free paired SE later; report hit share
        res[rn] = {"hit": int(hits), "rows_with_click": h.height, "hit_rate": hits / max(1, h.height)}
        pick.select("event_id", pl.col("itemID").alias(rn)).write_parquet(ROOT / f"work/r4/pick_{rn}.parquet")
    print("warm test policy hits:", json.dumps(res, indent=1))
    out["policy"] = res
    # paired difference model_full vs last
    a = pl.read_parquet(ROOT / "work/r4/pick_last.parquet").join(pl.read_parquet(ROOT / "work/r4/pick_model_full.parquet"), on="event_id") \
          .join(te_rows.select("event_id", "clicked_item"), on="event_id").filter(pl.col("clicked_item").is_not_null())
    d = ((a["model_full"] == a["clicked_item"]).cast(int) - (a["last"] == a["clicked_item"]).cast(int)).to_numpy()
    print(f"model_full - last: {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f} (n={len(d)}), differ on {np.mean(a['model_full'] != a['last']):.3f} of rows")

    # ---- cold rows (no past click): popularity windows ----
    cold = te_rows.filter(~pl.col("user_id").is_in(ui["user_id"].unique().implode()) & pl.col("clicked_item").is_not_null())
    for col in ("pop1", "pop5", "gc", "ctr_g"):
        rank = it.sort(col, descending=True).head(200).join(cat, on="itemID")
        c = cold.join(rank.select("itemID", col, "valid_from", "valid_to"), how="cross").filter(
            (pl.col("valid_from") <= pl.col("timestamp")) & (pl.col("timestamp") < pl.col("valid_to")))
        p = c.sort(col, descending=True).group_by("event_id").first()
        print(f"cold {col}: hit {(p['itemID'] == p['clicked_item']).mean():.4f} (n={p.height})")
    (ROOT / "work/r4/weights.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
