#!/usr/bin/env python3
"""Tests for the baked-mask feedback rules (venue_policy.own_rejections, build.read_feedback).

  python venue/test_feedback.py [--tmp DIR]

Review findings covered: (a) we are labelled something other than "self"; (b) no / renamed agent column, so
rivals' unpicked offers would be masked as ours; (c) CSV / TSV releases; (d) unknown event words / string events.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "agents")]
import polars as pl  # noqa: E402

import build  # noqa: E402
import venue_policy as vp  # noqa: E402

# us = team_07: user 1 rejected item 10, user 2 took item 20; rival team_03: user 1 did not take item 30
RELEASE_ALL = pl.DataFrame({"round": [1, 1, 1, 1], "user_id": [1, 2, 1, 2], "item_id": [10, 20, 30, 40],
                            "agent": ["team_07", "team_07", "team_03", "team_03"], "response": [0, 1, 0, 0]})


def raises(fn, *needles):
    try:
        fn()
    except vp.FeedbackError as e:
        msg = str(e)
        assert all(n in msg for n in needles), f"message lacks {needles}: {msg}"
        return msg
    raise AssertionError("no FeedbackError")


def test_a_other_self_label():
    raises(lambda: vp.own_rejections(RELEASE_ALL), "no row has agent == 'self'", "team_07", "--self")
    rej, info = vp.own_rejections(RELEASE_ALL, "team_07")
    assert rej == {1: {10}} and info["own_rows"] == 2 and info["pairs"] == 1, (rej, info)


def test_b_no_agent_column_refused_unless_own_only():
    own = RELEASE_ALL.filter(pl.col("agent") == "team_07").drop("agent")
    raises(lambda: vp.own_rejections(own), "no agent column", "--own-only")
    rej, info = vp.own_rejections(own, own_only=True)
    assert rej == {1: {10}} and info["own_rows"] == 2
    # the reproduced bug: a release of everyone WITHOUT an agent column used to mask the rival's item 30 / 40 too
    raises(lambda: vp.own_rejections(RELEASE_ALL.drop("agent")), "no agent column")


def test_b_renamed_agent_column_and_map():
    ren = RELEASE_ALL.rename({"agent": "team"})
    raises(lambda: vp.own_rejections(ren, "team_07"), "no agent column", "--map NAME=agent")
    cm, em = vp.parse_map("team=agent")
    rej, _ = vp.own_rejections(ren, "team_07", colmap=cm)
    assert rej == {1: {10}}


def test_b_own_only_with_several_labels_refused():
    raises(lambda: vp.own_rejections(RELEASE_ALL, own_only=True), "not only our rows")


def test_c_csv_tsv_parquet_same(tmp):
    want = vp.own_rejections(RELEASE_ALL, "team_07")[0]
    p = os.path.join(tmp, "fb.parquet")
    c = os.path.join(tmp, "fb.csv")
    t = os.path.join(tmp, "fb.tsv")
    RELEASE_ALL.write_parquet(p)
    RELEASE_ALL.write_csv(c)
    RELEASE_ALL.write_csv(t, separator="\t")
    for f in (p, c, t):
        fb, files = build.read_feedback([f])
        assert vp.own_rejections(fb, "team_07")[0] == want, f
    d = os.path.join(tmp, "dir")
    os.makedirs(d)
    RELEASE_ALL.head(2).write_csv(os.path.join(d, "r1.csv"))
    RELEASE_ALL.tail(2).write_parquet(os.path.join(d, "r2.parquet"))
    fb, files = build.read_feedback([d])
    assert len(files) == 2 and fb.height == 4 and vp.own_rejections(fb, "team_07")[0] == want
    fb, files = build.read_feedback([f"{c},{p}"])                 # comma-separated
    assert len(files) == 2


def test_d_unknown_event_words_hard_error():
    ev = RELEASE_ALL.drop("response").with_columns(event=pl.Series(["pass", "fav", "pass", "fav"]))
    msg = raises(lambda: vp.own_rejections(ev, "team_07"), "unknown event values", "fav", "pass", "--map")
    assert "event:" in msg
    cm, em = vp.parse_map("event:fav=accept,event:pass=reject")
    rej, _ = vp.own_rejections(ev, "team_07", eventmap=em)
    assert rej == {1: {10}}


def test_d_string_response_and_known_words():
    s = RELEASE_ALL.with_columns(response=pl.Series(["Skip", "play", "none", "replay"]))
    rej, _ = vp.own_rejections(s, "team_07")
    assert rej == {1: {10}}
    typed = RELEASE_ALL.with_columns(event=pl.Series(["skip", "play", "none", "none"]))   # numeric response wins
    assert vp.own_rejections(typed, "team_07")[0] == {1: {10}}


def test_bad_numeric_response_and_bad_map():
    raises(lambda: vp.own_rejections(RELEASE_ALL.with_columns(response=pl.Series([0, 2, 0, 0])), "team_07"),
           "other than 0/1")
    raises(lambda: vp.parse_map("event:x=maybe"), "accept or reject")
    raises(lambda: vp.parse_map("nonsense"), "bad --map entry")


def test_sim_release_own_unchanged():
    """The simulator's release=own file (agent 'self' everywhere) gives exactly the old filter's pairs."""
    fb = pl.DataFrame({"round": [1, 1, 2], "user_id": [5, 6, 5], "item_id": [1, 2, 3], "agent": ["self"] * 3,
                       "response": [0, 1, 0]})
    assert vp.own_rejections(fb)[0] == {5: {1, 3}}
    assert vp.rejections(fb) == {5: {1, 3}}


def test_runtime_never_fatal():
    out = vp.rejections(RELEASE_ALL)             # wrong label at run time: ignored with a note, no exception
    assert out == {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=None)
    a = ap.parse_args()
    tmp = a.tmp or tempfile.mkdtemp(prefix="fbtest_", dir=os.environ.get("VENUE_WORK"))
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    ok = fail = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.monotonic()
            try:
                fn(tmp) if fn.__code__.co_argcount else fn()
                ok += 1
                print(f"PASS {name} ({time.monotonic() - t:.1f}s)")
            except Exception as e:  # noqa: BLE001
                fail += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{ok} passed, {fail} failed")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
