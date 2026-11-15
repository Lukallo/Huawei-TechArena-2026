"""mode2 vs CONSC on round 4.
Part A (R4 input): agreement by segment; on differing warm rows, the features of each policy's pick.
  mode2 = polars re-implementation (verified == solution on every row it reached in time), so the 14,080 laptop
  early-fallback rows don't count against it.
Part B (R3 window, R4 population): history before a split day, 'game' = R3 window events before the split
  (CONSC's f = share of the user's game slates containing the item); score picks after the split.
  Rules: last, mode2, missdecay(0.1, 0.1), CONSC-like = missdecay + 2.0 * f. Pick-hit with paired SE.
"""
import json
from pathlib import Path

import numpy as np
import polars as pl

R = Path(__file__).resolve().parents[2]


def feats(fb, t_game, t_end):
    """per (user,item) over fb rows before t_end: c, shows, since (displays after last click w/o click), lt, f."""
    h = fb.filter(pl.col("timestamp") < t_end)
    clk = h.filter(pl.col("clicked") == 1)
    ui = clk.group_by("user_id", "itemID").agg(pl.len().cast(pl.Float64).alias("c"), pl.max("timestamp").cast(pl.Float64).alias("lt"))
    s = h.join(ui.select("user_id", "itemID", "lt"), on=["user_id", "itemID"]).group_by("user_id", "itemID").agg(
        pl.len().cast(pl.Float64).alias("shows"),
        ((pl.col("timestamp") > pl.col("lt")) & (pl.col("clicked") == 0)).sum().cast(pl.Float64).alias("since"))
    g = h.filter(pl.col("timestamp") >= t_game)
    ng = g.group_by("user_id").agg(pl.col("event_id").n_unique().alias("ng"))
    fi = g.group_by("user_id", "itemID").agg(pl.col("event_id").n_unique().alias("gi")).join(ng, on="user_id") \
          .with_columns(f=pl.col("gi") / pl.col("ng")).select("user_id", "itemID", "f")
    return ui.join(s, on=["user_id", "itemID"], how="left").join(fi, on=["user_id", "itemID"], how="left").with_columns(
        pl.col("f").fill_null(0.0), pl.col("shows").fill_null(pl.col("c")), pl.col("since").fill_null(0.0))


def md(m=0.1, d=0.1):
    num = pl.col("c") - m * (pl.col("shows") - pl.col("c"))
    return pl.when(num > 0).then(num / (1 + d * pl.col("since"))).otherwise(num)


RULES = {"last": pl.col("lt"),
         "mode2": pl.col("c") * 1e10 + pl.col("lt"),
         "missdecay": md() * 1e10 + pl.col("lt") * 1e-3,
         "consc_like": (md() + 2.0 * pl.col("f")) * 1e10 + pl.col("lt") * 1e-3}


def pick(cand, expr, key):
    return cand.with_columns(sc=expr).sort("sc", descending=True).group_by(key).first()


def part_a():
    d = R / "phase-2-round-4-input"
    fb = pl.read_parquet(d / "feedback_long.parquet")
    x = pl.read_csv(d / "x_pred.csv"); cat = pl.read_csv(d / "catalog.csv")
    F = feats(fb, 1736380800, 1e18)
    cand = x.join(F, on="user_id").join(cat, on="itemID").filter(
        (pl.col("valid_from") <= pl.col("timestamp")) & (pl.col("timestamp") < pl.col("valid_to")))
    m2 = pick(cand, RULES["mode2"], "rowid").select("rowid", pl.col("itemID").alias("mode2"))
    cs = pl.read_csv(R / "work/r4/preds_r4_consc.csv").rename({"itemID": "consc"})
    sol = pl.read_csv(R / "work/r4/preds_r4_mode2.csv").rename({"itemID": "mode2_sol"})
    a = x.join(cs, on="rowid").join(sol, on="rowid").join(m2, on="rowid", how="left")
    a = a.with_columns(warm=pl.col("mode2").is_not_null(), m=pl.coalesce("mode2", "mode2_sol"))
    print("== Part A: round-4 input, 400k rows")
    for w, g in a.group_by("warm"):
        print(f"  {'warm (valid past click)' if w[0] else 'no valid past click'}: rows {g.height}, same pick {(g['m'] == g['consc']).mean():.3f}")
    print(f"  all rows: same pick {(a['m'] == a['consc']).mean():.3f}, differ {(a['m'] != a['consc']).sum()}")
    dw = a.filter(pl.col("warm") & (pl.col("m") != pl.col("consc")))
    fx = lambda col: dw.select("rowid", "user_id", pl.col(col).alias("itemID")).join(F, on=["user_id", "itemID"], how="left")
    pm, pc = fx("m"), fx("consc")
    print(f"  differing warm rows {dw.height}: CONSC pick is a past click of the user {pc['c'].is_not_null().mean():.3f}")
    for nm, p in (("mode2 pick", pm), ("CONSC pick", pc)):
        print(f"    {nm:10s} clicks mean {p['c'].mean():.2f}, shows mean {p['shows'].mean():.2f}, skipped-since mean {p['since'].mean():.2f}, "
              f"consensus f mean {p['f'].mean():.3f}, most recent click share "
              f"{(p['lt'] == p.join(F.group_by('user_id').agg(pl.max('lt').alias('mx')), on='user_id')['mx']).mean():.3f}")
    # why: which component drives the difference
    j = pm.select("rowid", c_m="c", s_m="since", f_m="f").join(pc.select("rowid", c_c="c", s_c="since", f_c="f"), on="rowid")
    print(f"    CONSC pick has fewer clicks on {(j['c_c'] < j['c_m']).mean():.3f}, higher consensus f on {(j['f_c'] > j['f_m']).mean():.3f}, "
          f"fewer skips-since on {(j['s_c'] < j['s_m']).mean():.3f} of differing rows")
    cold = a.filter(~pl.col("warm"))
    print("  no-valid-click rows, top items: mode2 path", cold["m"].value_counts().sort("count", descending=True).head(3).rows(),
          "| CONSC", cold["consc"].value_counts().sort("count", descending=True).head(3).rows())


def part_b():
    fb = pl.read_parquet(R / "phase-2-round-4-input/feedback_long.parquet")  # == round-3 labels
    cat = pl.read_csv(R / "phase-2-round-3-input/catalog.csv")
    w0, w1 = json.loads((R / "phase-2-round-3-input/round_config.json").read_text())["window"]
    print("== Part B: R3 window head-to-head (R4 population), pick-hit on clicked rows with a valid past click")
    for k in (2, 3, 4):
        split = w0 + k * 86400
        F = feats(fb, w0, split)
        rnd = fb.filter((pl.col("timestamp") >= split) & (pl.col("timestamp") < w1))
        rows = rnd.group_by("event_id").agg(pl.first("user_id"), pl.first("timestamp"),
                                            pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("ci")).filter(pl.col("ci").is_not_null())
        cand = rows.join(F, on="user_id").join(cat, on="itemID").filter(
            (pl.col("valid_from") <= pl.col("timestamp")) & (pl.col("timestamp") < pl.col("valid_to")))
        H = {n: pick(cand, e, "event_id").select("event_id", (pl.col("itemID") == pl.col("ci")).cast(pl.Int8).alias(n)) for n, e in RULES.items()}
        J = H["last"]
        for n in RULES:
            if n != "last":
                J = J.join(H[n], on="event_id")
        line = f"  split day {k} (n={J.height}): " + ", ".join(f"{n} {J[n].mean():.4f}" for n in RULES)
        dd = (J["mode2"].cast(int) - J["consc_like"].cast(int)).to_numpy()
        print(line + f" | mode2 - consc_like {dd.mean():+.4f} +- {dd.std() / np.sqrt(len(dd)):.4f}")


if __name__ == "__main__":
    part_a()
    part_b()
