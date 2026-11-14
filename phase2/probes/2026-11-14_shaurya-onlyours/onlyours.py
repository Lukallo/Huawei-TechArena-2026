"""Issue #131: how often does an item that ONLY WE offered win?  (analysis only)

For every clicked pooled row of a round where our offer is on the slate, estimate whether we were the only team
offering it (proxies below) and report our win rate on 'likely only ours' rows vs the mode-4 break-even (31.9 %),
with user-clustered SEs. Also splits rows where our item != the mode-2 pick (= the mode-4 switches in round 2),
and (--analogue) the win rate of rarely-offered own past clicks when they are on the slate.

Round-1 dry run (as run for the report):
  S=<folder holding venue_data/ from branch luka/round1-labels, e.g. git archive origin/luka/round1-labels venue_data | tar -x -C $S>
  python -I phase2/probes/2026-11-14_shaurya-onlyours/onlyours.py --labels $S/r2in/venue_data/round-1/phase-2-round-1-labels.csv.gz \
     --start 1736380800 --end 1736812800 \
     --xpred data/round-1/phase-2-round-1-input/x_pred.csv \
     --ours $S/r2in/venue_data/round-1/r1_ours_submitted_model_r1sf.csv \
     --catalog data/round-1/phase-2-round-1-input/catalog.parquet --analogue

Round 2, once the round-2 labels exist (long csv event_id,user_id,timestamp,itemID,clicked incl. history; adjust path):
  python -I phase2/probes/2026-11-14_shaurya-onlyours/onlyours.py --labels <ROUND-2-LABELS.csv.gz> --start 1736812800 --end 1737244800 \
     --xpred $S/r2in/venue_data/round-2/phase-2-round-2-input/x_pred.parquet \
     --ours $S/r2in/venue_data/round-2/r2_ours_submitted_model_r2m4.csv \
     --catalog $S/r2in/venue_data/round-2/phase-2-round-2-input/catalog.parquet \
     --prev data/round-1/phase-2-round-1-input/x_pred.csv:$S/r2in/venue_data/round-1/r1_ours_submitted_model_r1sf.csv \
     --analogue
  (--prev XPRED:OURS, repeatable, = our offers in earlier pooled rounds, so rival shares exclude our own offers.)

Proxies for "only ours" (rival = any slate appearance on a row where our offer was a different item):
  pshare   share of the user's earlier pooled slates containing the item (incl. our own offers)
  rshare   same, rival-attributable only (earlier rows where we did not offer it)
  loo      rival share over ALL the user's other pooled rows of this round (before and after) where we did not
           offer it: the best ex-post proxy (rivals are mostly deterministic per user)
  pastclk  item is a valid past click of the user before the row (rivals re-offer past clicks)
  dayfreq  share of that day's pooled slates (all users) with the item, excluding rows where we offered it
  size     slate size (more distinct items => fewer duplicates)
"""
import argparse, collections, sys
import numpy as np, pandas as pd, polars as pl

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from core import cl_se  # noqa: E402

POOLED_FROM = 1736380800; DAY = 86400; BE = 0.319


def rd(p):
    return pl.read_parquet(p) if p.endswith(".parquet") else pl.read_csv(p)


def offers(xp, ours):
    m = rd(xp).join(rd(ours), on="rowid").select("user_id", pl.col("timestamp").cast(pl.Int64), "itemID")
    dup = m.group_by("user_id", "timestamp").len().filter(pl.col("len") > 1)
    m = m.join(dup.select("user_id", "timestamp"), on=["user_id", "timestamp"], how="anti")
    return {(u, t): i for u, t, i in m.iter_rows()}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--labels", required=True); a.add_argument("--start", type=int, required=True)
    a.add_argument("--end", type=int, required=True); a.add_argument("--xpred", required=True)
    a.add_argument("--ours", required=True); a.add_argument("--catalog", required=True)
    a.add_argument("--prev", action="append", default=[]); a.add_argument("--analogue", action="store_true")
    A = a.parse_args()
    lab = rd(A.labels).with_columns(pl.col("timestamp").cast(pl.Int64))
    ev = (lab.group_by("event_id").agg(pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("itemID").alias("items"),
          pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("clk")).sort(["timestamp", "event_id"]))
    ev = ev.filter(pl.col("timestamp") < A.end)
    cat = rd(A.catalog); vf = dict(zip(cat["itemID"], cat["valid_from"])); vt = dict(zip(cat["itemID"], cat["valid_to"]))
    valid = lambda it, t: it in vf and vf[it] <= t < vt[it]
    our = offers(A.xpred, A.ours)
    prev = {}
    for p in A.prev:
        x, o = p.split(":"); prev.update(offers(x, o))
    E = list(zip(ev["event_id"], ev["user_id"], ev["timestamp"], ev["items"], ev["clk"]))
    rnd = [e for e in E if A.start <= e[2] < A.end]
    print(f"events {len(E):,}; round rows {len(rnd):,}; our offers {len(our):,}; matched to round rows "
          f"{sum((u, t) in our for _, u, t, _, _ in rnd):,}")

    # leave-one-out in-round rival share per (user, item), and per-day rival frequency
    uin = collections.defaultdict(lambda: [0, collections.Counter(), collections.Counter()])  # rows, item on slate, rows we offered item
    dayn = collections.Counter(); dayc = collections.Counter()
    for _, u, t, items, _ in rnd:
        o = our.get((u, t)); s = uin[u]; s[0] += 1; d = (t - POOLED_FROM) // DAY; dayn[d] += 1
        if o is not None: s[2][o] += 1
        for it in set(items):
            if it != o: s[1][it] += 1; dayc[(d, it)] += 1

    U = collections.defaultdict(lambda: {"clk": [], "np": 0, "ps": collections.Counter(), "rs": collections.Counter(),
                                         "po": collections.Counter(), "seen": collections.Counter()})
    rows, ana = [], []
    for eid, u, t, items, c in E:
        s = U[u]; sl = set(items); inr = A.start <= t < A.end
        if inr:
            o = our.get((u, t))
            # mode-2 pick from pre-round history (as submitted): most-clicked valid past click, tie -> most recent
            cnt = collections.Counter(); last = {}; cnt_row = collections.Counter()
            for ts, it in s["clk"]:
                if valid(it, t):
                    cnt_row[it] += 1
                    if ts < A.start: cnt[it] += 1; last[it] = ts
            m2 = max(cnt, key=lambda i: (cnt[i], last[i])) if cnt else None
            if c is not None and o is not None:
                q = uin[u]; other = q[0] - 1 - (q[2][o] - 1)       # other in-round rows where we did not offer o
                loo = q[1][o] / other if other > 0 else np.nan
                d = (t - POOLED_FROM) // DAY
                rows.append(dict(user=u, t=t, on=o in sl, won=float(o == c), size=len(sl), pshare=s["ps"][o] / s["np"] if s["np"] else np.nan,
                                 rshare=s["rs"][o] / s["np"] if s["np"] else np.nan, npool=s["np"], loo=loo, n_other=other,
                                 pastclk=cnt_row[o], pre_clk=cnt[o], is_m2=(o == m2), m2=m2 is not None, m2won=float(m2 is not None and c == m2), m2on=(m2 in sl),
                                 dayfreq=dayc[(d, o)] / dayn[d], dayrival=dayc[(d, o)], seen=s["seen"][o],
                                 rinf=s["np"] - s["po"][o], rshare2=s["rs"][o] / (s["np"] - s["po"][o]) if s["np"] > s["po"][o] else np.nan))
            if A.analogue and c is not None:
                for it in sl:
                    if cnt_row[it] > 0:
                        ana.append(dict(user=u, won=float(it == c), k=cnt_row[it], ours=(it == o), is_m2=(it == m2 if m2 else False),
                                        dayrival=dayc[((t - POOLED_FROM) // DAY, it)], size=len(sl),
                                        rinf=s["np"] - s["po"][it], rs=s["rs"][it],
                                        pshare=s["ps"][it] / s["np"] if s["np"] else np.nan,
                                        rshare=s["rs"][it] / s["np"] if s["np"] else np.nan))
        # update state (after the row)
        if t >= POOLED_FROM:
            o = our.get((u, t)) if inr else prev.get((u, t)); s["np"] += 1
            if o is not None: s["po"][o] += 1
            for it in sl:
                s["ps"][it] += 1
                if it != o: s["rs"][it] += 1
        o = our.get((u, t)) if inr else prev.get((u, t))
        for it in sl:
            if it != o: s["seen"][it] += 1
        if c is not None: s["clk"].append((t, c))

    R = pd.DataFrame(rows)
    print(f"\nclicked round rows with our offer: {len(R):,}; our offer on slate: {100*R.on.mean():.2f} %  (should be 100)")
    R = R[R.on].copy()
    tab(R, "ALL clicked rows, our item on slate")
    tab(R[~R.is_m2], "rows where our item is NOT the mode-2 pick (round 2: the mode-4 switches)")
    tab(R[~R.is_m2 & (R.pastclk > 0)], "NOT mode-2 pick AND our item is a valid own past click (mode-4-like)")
    # direct verdict on switched rows: our (exact) win rate vs the mode-2 pick's observed win rate (a lower bound for
    # mode 2: when only we would have offered it, it is now off the slate)
    W = R[R.m2 & ~R.is_m2]
    if len(W):
        d = W.won.values - W.m2won.values; u = W.user.values; one = np.ones(len(W))
        print(f"\n### Switched warm rows (our item != mode-2 pick), n {len(W):,}, users {W.user.nunique():,}\n"
              f"our item won {100*W.won.mean():.1f} ± {100*cl_se(W.won.values, one, u):.1f}; mode-2 pick won {100*W.m2won.mean():.1f} ± "
              f"{100*cl_se(W.m2won.values, one, u):.1f} (mode-2 pick on slate {100*W.m2on.mean():.1f} %); "
              f"diff {100*d.mean():+.1f} ± {100*cl_se(d, one, u):.1f}. If diff < 0 even before crediting mode 2 for its off-slate rows, mode 4 lost.")
    if A.analogue and ana:
        X = pd.DataFrame(ana)
        X["k_b"] = X.k.clip(upper=3).astype(str).replace({"3": "3+"})
        print("\n### Analogue: own valid past clicks on the slate (any offerer), win rate = P(clicked | on slate)\n")
        out = []
        for nm, g in [("all", X), ("not mode-2 pick", X[~X.is_m2]), ("not m2, rshare<10%", X[~X.is_m2 & (X.rshare < .1)]),
                      ("not m2, pshare<10%", X[~X.is_m2 & (X.pshare < .1)]), ("not m2, rshare<10%, offered by a rival", X[~X.is_m2 & (X.rshare < .1) & ~X.ours]),
                      ("not m2, rshare<10%, offered by us", X[~X.is_m2 & (X.rshare < .1) & X.ours]),
                      ("not m2, offered by us, dayrival=0", X[~X.is_m2 & X.ours & (X.dayrival == 0)]),
                      ("not m2, offered by us, dayrival=0, size>=5", X[~X.is_m2 & X.ours & (X.dayrival == 0) & (X["size"] >= 5)]),
                      ("not m2, offered by us, dayrival>=1", X[~X.is_m2 & X.ours & (X.dayrival >= 1)]),
                      ("mode-2 pick (reference)", X[X.is_m2])]:
            for k in ["1", "2", "3+", "any"]:
                gg = g if k == "any" else g[g.k_b == k]
                out.append(line(gg, f"{nm} | clicks {k}"))
        print(pd.DataFrame(out).to_markdown(index=False))


def line(g, nm):
    if len(g) == 0: return dict(cell=nm, n=0, users=0, win="-", vs_BE="-")
    w = g.won.values; se = cl_se(w, np.ones(len(g)), g.user.values); m = w.mean()
    return dict(cell=nm, n=len(g), users=g.user.nunique(), win=f"{100*m:.1f} ± {100*se:.1f}", vs_BE=f"{100*(m-BE):+.1f} ({(m-BE)/se:+.1f} SE)" if se > 0 else "-")


def tab(R, title):
    print(f"\n### {title}  (break-even {100*BE:.1f} %)\n")
    out = [line(R, "all")]
    cells = [("pshare<10%", R.pshare < .1), ("pshare<50%", R.pshare < .5), ("pshare>=50%", R.pshare >= .5), ("pshare n/a (no earlier pooled)", R.pshare.isna()),
             ("rshare=0", R.rshare == 0), ("rshare<10%", R.rshare < .1), ("rshare>=50%", R.rshare >= .5),
             ("loo=0 (n_other>=3)", (R.loo == 0) & (R.n_other >= 3)), ("loo<10% (n_other>=3)", (R.loo < .1) & (R.n_other >= 3)),
             ("loo>=50% (n_other>=3)", (R.loo >= .5) & (R.n_other >= 3)), ("loo n/a (no other rows)", R.loo.isna()),
             ("not a valid past click", R.pastclk == 0), ("valid past click", R.pastclk > 0),
             ("dayfreq<0.01%", R.dayfreq < 1e-4), ("dayfreq>=1%", R.dayfreq >= .01)]
    for s in sorted(R["size"].clip(upper=8).unique()):
        cells.append((f"size {s}{'+' if s == 8 else ''}", R["size"].clip(upper=8) == s))
    nov = (R.pastclk == 0) & (R.seen == 0) & (R.dayrival == 0)
    pc = (R.pastclk > 0) & (R.dayrival == 0) & (R.rinf >= 3) & (R.rshare2 == 0)
    cells += [("rshare2 (proper denom.) =0, >=3 informative rows", (R.rinf >= 3) & (R.rshare2 == 0)),
              ("rshare2 >=50%, >=3 informative rows", (R.rinf >= 3) & (R.rshare2 >= .5)),
              ("rshare2 n/a (we offered it on every earlier pooled row)", R.rshare2.isna()),
              ("no rival offered it to anyone that day (dayrival=0)", R.dayrival == 0),
              ("dayrival>=10", R.dayrival >= 10),
              ("user never saw it on a non-our slate", R.seen == 0),
              ("STRICT-novel: not past click & never seen & dayrival=0", nov),
              ("STRICT-novel & size<=4", nov & (R["size"] <= 4)), ("STRICT-novel & size>=5", nov & (R["size"] >= 5)),
              ("STRICT-pastclick: past click & dayrival=0 & rshare2=0 (>=3 inf. rows)", pc),
              ("STRICT-pastclick & clicks 1", pc & (R.pastclk == 1)), ("STRICT-pastclick & clicks 2", pc & (R.pastclk == 2)),
              ("STRICT-pastclick & clicks 3+", pc & (R.pastclk >= 3)),
              ("past click & dayrival=0 (any rshare)", (R.pastclk > 0) & (R.dayrival == 0)),
              ("past click & dayrival=0 & clicks 1", (R.pastclk == 1) & (R.dayrival == 0)),
              ("past click & dayrival=0 & clicks 2", (R.pastclk == 2) & (R.dayrival == 0)),
              ("past click & dayrival=0 & clicks 3+", (R.pastclk >= 3) & (R.dayrival == 0)),
              ("past click & dayrival>=1", (R.pastclk > 0) & (R.dayrival >= 1))]
    cells += [("BEST: loo=0 & rshare=0 & dayfreq<0.01% (n_other>=3)", (R.loo == 0) & (R.n_other >= 3) & (R.rshare.fillna(0) == 0) & (R.dayfreq < 1e-4)),
              ("BEST & size>=6", (R.loo == 0) & (R.n_other >= 3) & (R.rshare.fillna(0) == 0) & (R.dayfreq < 1e-4) & (R["size"] >= 6))]
    for nm, msk in cells: out.append(line(R[msk], nm))
    print(pd.DataFrame(out).to_markdown(index=False))


if __name__ == "__main__":
    main()
