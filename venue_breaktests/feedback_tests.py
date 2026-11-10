#!/usr/bin/env python3
"""Delta re-test of `run.sh mask --feedback` parsing (marsellus/venue >= 8363e111). Laptop / box only, never the VM.

    python venue_breaktests/feedback_tests.py VENUE_REPO DATA_DIR RELEASED.parquet WORKDIR

RELEASED = a market release=all feedback file (agent column with 'self' + rivals), e.g. mk/released/us/r1.parquet.
Builds variants of it and runs `run.sh mask DATA OUT --feedback ... --no-check` per case; checks that the build
either bakes exactly the expected (user, item) pairs (our rows with response 0) or refuses with a clear message
(no traceback). One end-to-end case runs with the check. Prints PASS / BUG per case.
"""
import os
import re
import subprocess
import sys

import polars as pl

V, D, REL, W = (os.path.abspath(x) for x in sys.argv[1:5])
os.makedirs(W, exist_ok=True)
fb = pl.read_parquet(REL)
own = fb.filter(pl.col("agent") == "self")
expect = own.filter(pl.col("response") == 0).select("user_id", "item_id").unique().height
rows = []


def run(name, feedback, extra=(), want="bake", n_expect=expect, check=False):
    out = os.path.join(W, "subs", name)
    cmd = ["bash", os.path.join(V, "venue", "run.sh"), "mask", D, out, "--feedback", feedback, *extra]
    if not check:
        cmd.append("--no-check")
    p = subprocess.run(cmd, capture_output=True, text=True)
    log = p.stdout + p.stderr
    open(os.path.join(W, f"{name}.log"), "w").write(log)
    m = re.search(r"baked (\d+) pairs", log)
    tb = "Traceback" in log
    if want == "bake":
        ok = p.returncode == 0 and m is not None and int(m.group(1)) == n_expect and not tb
        if check:
            ok = ok and "CHECK PASS" in log
        got = f"rc {p.returncode}, baked {m.group(1) if m else '-'} (expect {n_expect})" + ("; CHECK PASS" if "CHECK PASS" in log else "")
    else:
        msg = next((ln.strip() for ln in log.splitlines() if ln.lstrip().startswith("!!") and re.search(want, ln)), "")
        ok = p.returncode != 0 and not tb and bool(msg)
        got = f"rc {p.returncode}, {'traceback; ' if tb else ''}msg: {msg[:110] or log.strip().splitlines()[-1][:110]}"
    rows.append((name, "PASS" if ok else "BUG", got))
    print(f"{'PASS' if ok else 'BUG ':4s}  {name:28s} {got}", flush=True)


def wr(df, name, fmt="parquet"):
    p = os.path.join(W, name)
    if fmt == "parquet":
        df.write_parquet(p)
    elif fmt == "csv":
        df.write_csv(p)
    else:
        df.write_csv(p, separator="\t")
    return p


run("a_self_default", REL)
relab = fb.with_columns(pl.when(pl.col("agent") == "self").then(pl.lit("team07")).otherwise(pl.col("agent")).alias("agent"))
run("a_relabelled_with_self", wr(relab, "relab.parquet"), ["--self", "team07"])
run("a_relabelled_no_self_refuses", wr(relab, "relab.parquet"), want=r"(?i)label|self")
run("b_no_agent_all_rows_refuses", wr(fb.drop("agent"), "noagent_all.parquet"), want=r"(?i)agent")
run("b_own_only", wr(own.drop("agent"), "own_noagent.parquet"), ["--own-only"])
run("b_renamed_agent_map", wr(fb.rename({"agent": "team"}), "renamed.parquet"), ["--map", "team=agent"])
run("d_csv", wr(fb, "fb.csv", "csv"))
run("d_tsv", wr(fb, "fb.tsv", "tsv"))
os.makedirs(os.path.join(W, "fbdir"), exist_ok=True)
half = fb.height // 2
p1 = wr(fb[:half], "fbdir/p1.parquet")
p2 = wr(fb[half:], "fbdir/p2.parquet")
run("d_folder", os.path.join(W, "fbdir"))
run("d_comma_list", f"{p1},{p2}")
words = fb.with_columns(pl.when(pl.col("response") == 1).then(pl.lit("play")).otherwise(pl.lit("skip")).alias("response"))
run("c_known_words_play_skip", wr(words, "words.parquet"))
odd = fb.with_columns(pl.when(pl.col("response") == 1).then(pl.lit("liked")).otherwise(pl.lit("meh")).alias("response"))
run("c_unknown_words_refuse", wr(odd, "odd.parquet"), want=r"(?i)map|word|unknown|response")
run("c_unknown_words_mapped", wr(odd, "odd.parquet"), ["--map", "event:liked=accept", "--map", "event:meh=reject"])
nul = fb.with_columns(pl.when(pl.int_range(pl.len()) % 50 == 0).then(None).otherwise(pl.col("item_id")).alias("item_id"))
own_nul = nul.filter((pl.col("agent") == "self") & (pl.col("response") == 0)).drop_nulls("item_id")
run("x_null_items_in_feedback", wr(nul, "nul.parquet"), n_expect=own_nul.select("user_id", "item_id").unique().height)
run("e2e_with_self_and_check", wr(relab, "relab.parquet"), ["--self", "team07", "--limit", "60"], check=True)
n_bug = sum(r[1] != "PASS" for r in rows)
print(f"\n{len(rows) - n_bug}/{len(rows)} PASS")
sys.exit(1 if n_bug else 0)
