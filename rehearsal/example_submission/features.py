"""Leak-free baseline features for the Phase 1 row format (one row = one item shown in one event).

Statistics come from TRAIN only (stats.parquet, written at training time); the history columns come from the row
itself (clicks strictly before the event). Polars only.
"""
import polars as pl

ITEM_RE = r"itm_[0-9a-f]+"
PRIOR_N = 20.0  # smoothing for click rates


def read(path, n_rows=None):
    return pl.read_csv(path, infer_schema=False, n_rows=n_rows).with_columns(
        pl.col("timestamp").cast(pl.Int64), pl.col("time_bucket").cast(pl.Int8), pl.col("day_type").cast(pl.Int8))


def fit_stats(train: pl.DataFrame) -> dict:
    y = pl.col("clicked").cast(pl.Float64)
    g = float(train["clicked"].cast(pl.Float64).mean())
    item = train.group_by("item_id").agg(y.sum().alias("i_clk"), pl.len().alias("i_imp"))
    user = train.group_by("user_id").agg(y.sum().alias("u_clk"), pl.len().alias("u_imp"))
    return {"global_ctr": g, "item": item, "user": user}


def build(df: pl.DataFrame, stats: dict) -> pl.DataFrame:
    """Returns df with feature columns. Row ORDER may change (joins): always key outputs by `rowid`."""
    g = stats["global_ctr"]
    hi = pl.col("history_item_ids").str.extract_all(ITEM_RE)
    ht = pl.col("history_timestamps").str.extract_all(r"\d+").cast(pl.List(pl.Int64))
    out = (df.with_columns(hi.alias("_hi"), ht.alias("_ht"))
             .join(stats["item"], on="item_id", how="left")
             .join(stats["user"], on="user_id", how="left")
             .with_columns(pl.col("i_clk", "i_imp", "u_clk", "u_imp").fill_null(0))
             .with_columns(
                 ((pl.col("i_clk") + PRIOR_N * g) / (pl.col("i_imp") + PRIOR_N)).alias("item_ctr"),
                 ((pl.col("u_clk") + PRIOR_N * g) / (pl.col("u_imp") + PRIOR_N)).alias("user_ctr"),
                 (pl.col("i_imp") + 1).log().alias("item_log_imp"),
                 (pl.col("u_imp") + 1).log().alias("user_log_imp"),
                 pl.col("_hi").list.len().alias("hist_len"),
             ))
    # item-in-history count and recency: explode once, aggregate back per row
    ex = (out.select("rowid", "item_id", "timestamp", "_hi", "_ht").explode("_hi", "_ht")
             .filter(pl.col("_hi") == pl.col("item_id"))
             .group_by("rowid").agg(pl.len().alias("item_in_hist"),
                                    (pl.col("timestamp").first() - pl.col("_ht").max()).alias("since_item_click")))
    out = (out.join(ex, on="rowid", how="left")
              .with_columns(pl.col("item_in_hist").fill_null(0),
                            (pl.col("since_item_click").fill_null(10**8).cast(pl.Float64) + 1).log().alias("log_since_item"),
                            (pl.col("timestamp") - pl.col("_ht").list.max()).fill_null(10**8).cast(pl.Float64)
                            .add(1).log().alias("log_since_last_click"))
              .with_columns(  # within-slate context: item ctr relative to the slate
                  (pl.col("item_ctr") - pl.col("item_ctr").mean().over("event_id")).alias("item_ctr_rel"),
                  pl.col("item_ctr").rank("ordinal", descending=True).over("event_id").alias("item_ctr_rank"),
                  pl.len().over("event_id").alias("slate_size")))
    return out


FEATURES = ["item_ctr", "user_ctr", "item_log_imp", "user_log_imp", "hist_len", "item_in_hist", "log_since_item",
            "log_since_last_click", "item_ctr_rel", "item_ctr_rank", "slate_size", "time_bucket", "day_type"]
