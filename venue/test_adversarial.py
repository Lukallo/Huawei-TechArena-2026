#!/usr/bin/env python3
"""Adversarial regression tests for venue/diagnose.py (independent re-review of f9fb620c, 9 Nov 2026).

  python venue/test_adversarial.py [--out DIR]

Rule under test (decision #46, after review 5): the POLICY is ALWAYS `mask`, never an automatic switch; possible
switches are CANDIDATE lines for a human, each with >= 3 CHECK lines; a failure exits with a clear message that
ends "KEEP the current policy (`mask`)".
Worlds are hand-built (the reviewers' gen.py / t1-t3 / r3 / r4 / winston's diag_cases.py, folded in): one offer per
agent per request, our agent 'self' plus rivals that copy our item with a given probability, a user model U1
(Gumbel MNL) or U2 (argmax over a cut), and a collision rule (split / first / faster / nobody / rivalwins).
Expected outcome: 'mask' (no candidate), 'mask+<candidates>' (mnlclone / r1fast / value, sorted) or 'EXIT'.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import time

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diagnose  # noqa: E402

KEEP = "KEEP the current policy"


def world(n_req=5000, n_items=500, copy=(), rule="split", seed=0, umodel="U1", pbias=None, lat_conf=False,
          rival_resp_nan=False, n_rounds=1, users=None):
    """copy: one copy probability per rival (it offers our item with that probability, else a zipf item)."""
    rng = np.random.default_rng(seed)
    A = 1 + len(copy)
    uid = rng.integers(0, users or n_req, n_req)
    ours = rng.integers(0, n_items, n_req)
    O = np.zeros((n_req, A), np.int64)
    O[:, 0] = ours
    for a, c in enumerate(copy, 1):
        m = rng.random(n_req) < c
        O[:, a] = np.where(m, ours, rng.zipf(1.5, n_req) % n_items)
    util = rng.normal(0, 1, (n_req, A))
    for a in range(1, A):
        same = O[:, a] == O[:, 0]
        util[same, a] = util[same, 0]
    if umodel == "U1":
        tot = util + rng.gumbel(size=util.shape)
        b = np.argmax(tot, 1)
        pick = tot[np.arange(n_req), b] > 0.5 + rng.gumbel(size=n_req)
    else:
        b = np.argmax(util, 1)
        pick = util[np.arange(n_req), b] > 0.3
    chosen = np.where(pick, O[np.arange(n_req), b], -1)
    offered = O == chosen[:, None]
    k = offered.sum(1)
    coll = k >= 2
    pos = np.argsort(rng.random((n_req, A)), 1)
    lat = rng.random((n_req, A))
    resp = offered.copy()
    if rule == "first":
        win = np.argmin(np.where(offered, pos, 99), 1)
        resp = np.where(coll[:, None], np.arange(A)[None] == win[:, None], offered) & offered
    elif rule == "faster":
        win = np.argmin(np.where(offered, lat, 99), 1)
        resp = np.where(coll[:, None], np.arange(A)[None] == win[:, None], offered) & offered
    elif rule == "nobody":
        resp = offered & ~coll[:, None]
    elif rule == "rivalwins":
        win = np.where(offered[:, 1], 1, np.argmax(offered, 1))
        resp = np.where(coll[:, None], np.arange(A)[None] == win[:, None], offered) & offered
    if lat_conf:                    # rival A is always faster than us, rival B always slower: never flips
        lat[:, 1] = lat[:, 0] * 0.5
        lat[:, 2:] = lat[:, 0:1] + 1 + lat[:, 2:]
    reward = np.where(coll[:, None] & (rule == "split"), offered / np.maximum(k, 1)[:, None], resp.astype(float))
    p = 1 / (1 + np.exp(-(util[:, 0] + 0.3 * rng.standard_normal(n_req))))
    if pbias == "over":
        p = p ** 0.2
    elif pbias == "flat":
        p = 0.5 + 0.01 * (p - 0.5)
    elif pbias == "inverted":
        p = 1 - p
    names = ["self"] + [f"rival_{chr(65 + i)}" for i in range(A - 1)]
    rnd = (np.arange(n_req) % n_rounds) + 1
    rid = [f"r{r}_q{i}" for i, r in enumerate(rnd)]
    respf = resp.T.ravel().astype(float)
    if rival_resp_nan:
        respf = np.where(np.repeat(np.arange(A), n_req) == 0, respf, np.nan)
    P = np.full((n_req, A), np.nan)
    P[:, 0] = p
    return pl.DataFrame(dict(round=np.tile(rnd, A), request_id=rid * A, user_id=np.tile(uid, A),
                             agent=np.repeat(names, n_req), item_id=O.T.ravel(), response=respf,
                             chosen_item=np.tile(chosen, A), reward=reward.T.ravel(), position=pos.T.ravel(),
                             latency=lat.T.ravel(), p=P.T.ravel()))


RESULTS = []


def world3(n_req=6000, n_items=800, copy=(0.1, 0.1), rule="split", seed=0, users=None, heavy=None, pick_p=0.5):
    """Third review's world (r3.py): the user picks one offered item uniformly w.p. pick_p; rule split | first |
    faster | nobody | priority (the highest agent index wins ties). Returns (frame, offers matrix)."""
    rng = np.random.default_rng(seed)
    A = 1 + len(copy)
    uid = rng.integers(0, users or n_req, n_req)
    if heavy is not None:
        uid = np.where(rng.random(n_req) < heavy, 0, uid)
    ours = rng.integers(0, n_items, n_req)
    O = np.zeros((n_req, A), np.int64)
    O[:, 0] = ours
    for a, c in enumerate(copy, 1):
        m = rng.random(n_req) < c
        O[:, a] = np.where(m, ours, (rng.zipf(1.5, n_req) + 7 * a) % n_items)
    pick = rng.random(n_req) < pick_p
    slot = rng.integers(0, A, n_req)
    chosen = np.where(pick, O[np.arange(n_req), slot], -1)
    offered = O == chosen[:, None]
    k = offered.sum(1)
    coll = k >= 2
    pos = np.argsort(rng.random((n_req, A)), 1).astype(float)
    lat = rng.random((n_req, A))
    resp = offered.copy()
    if rule == "faster":
        win = np.argmin(np.where(offered, lat, 99), 1)
        resp = np.where(coll[:, None], np.arange(A)[None] == win[:, None], offered) & offered
    elif rule == "nobody":
        resp = offered & ~coll[:, None]
    elif rule == "priority":
        win = A - 1 - np.argmax(offered[:, ::-1], 1)
        resp = np.where(coll[:, None], np.arange(A)[None] == win[:, None], offered) & offered
    reward = np.where(coll[:, None] & (rule == "split"), offered / np.maximum(k, 1)[:, None], resp.astype(float))
    names = ["self"] + [f"rival_{chr(65 + i)}" for i in range(A - 1)]
    rid = [f"q{i}" for i in range(n_req)]
    return pl.DataFrame(dict(round=np.ones(n_req * A, np.int64), request_id=rid * A, user_id=np.tile(uid, A),
                             agent=np.repeat(names, n_req), item_id=O.T.ravel(), response=resp.T.ravel().astype(float),
                             chosen_item=np.tile(chosen, A), reward=reward.T.ravel(), position=pos.T.ravel(),
                             latency=lat.T.ravel())), O


def run(out, df_or_text, name, expect, args=(), fmt="parquet"):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, "r1." + fmt)
    if isinstance(df_or_text, dict):             # several files (sub-folders allowed): diagnose reads the folder
        for k, df in df_or_text.items():
            p = os.path.join(d, f"{k}.{fmt}")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            df.write_parquet(p) if fmt == "parquet" else df.write_csv(p)
        f = d
    elif isinstance(df_or_text, str):
        with open(f, "w") as fh:
            fh.write(df_or_text)
    elif fmt == "parquet":
        df_or_text.write_parquet(f)
    else:
        df_or_text.write_csv(f)
    t = time.time()
    so, se = io.StringIO(), io.StringIO()
    got, info = None, ""
    try:
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            rep = diagnose.main([f, "--json", os.path.join(d, "out", "d.json"), "--boot", "40", "--quiet", *args])
        pol = rep["7_policy"]["policy"]
        # decision #46 (review 5): the POLICY is ALWAYS mask; every switch is a CANDIDATE with >= 3 CHECK lines
        if pol["rung"] != "mask" or not pol["default"] or pol["switch_rules"]:
            got = f"AUTO-SWITCH:{pol['rung']}"
        else:
            got = "mask"
            for cd in sorted(pol.get("candidates") or [], key=lambda c: c["label"]):
                got += "+" + cd["label"] + ("" if len(cd.get("checklist") or []) >= 3 else "-without-checklist")
        info = f"coll={rep['4_collisions'].get('rule')} twin={rep['4_collisions'].get('twin_rate_lo95')}"
    except SystemExit as e:
        msg = str(e)
        got = "EXIT" if KEEP in msg else "EXIT-without-KEEP"
        info = msg[:110].replace("\n", " ")
    except Exception as e:  # a traceback is a failure
        got, info = "CRASH", f"{type(e).__name__}: {e}"[:110]
    ok = got == expect
    RESULTS.append((name, expect, got, ok, round(time.time() - t, 1), info))
    print(f"{'ok  ' if ok else 'FAIL'} {name:34s} expect {expect:9s} got {got:9s} ({time.time() - t:4.1f}s)  {info}",
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(os.environ.get("VENUE_WORK", os.path.expanduser("~/venue_work")),
                                                  "diag_adversarial"))
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    W = world
    # ---- baselines (switch only where the evidence is strong)
    run(out, W(copy=(0.1, 0.1)), "base_split", "mask")
    run(out, W(copy=(0.95,)), "twin95", "mask+mnlclone")
    run(out, W(copy=(0.1, 0.1), rule="nobody"), "nobody", "mask+mnlclone")
    run(out, W(copy=(0.5, 0.5), rule="faster"), "faster", "mask+r1fast")
    # ---- review 1: the twin rule counts ONE rival, lower 95% bound >= 0.90
    run(out, W(copy=(0.75, 0.75)), "two_clones_75", "mask")
    run(out, W(copy=(0.6, 0.6, 0.6)), "three_copiers_60", "mask")
    run(out, W(copy=(0.85,)), "one_copier_85", "mask")
    run(out, W(copy=(0.88,), n_req=1000), "one_copier_88_n1000", "mask")
    for c in (0.6, 0.85):
        for n in (1000, 5000):
            run(out, W(copy=(c, 0.05), n_req=n), f"copier{c}_n{n}", "mask")
    run(out, W(copy=(0.95,), n_req=120), "twin_n120", "mask")
    # ---- review 2: blank rival responses are unknown, never 0
    run(out, W(copy=(0.5,), rule="rivalwins", rival_resp_nan=True), "rivalNaN_rivalwins", "mask")
    run(out, W(copy=(0.5,), rule="first", rival_resp_nan=True), "rivalNaN_first", "mask")
    run(out, W(copy=(0.5,), rule="split", rival_resp_nan=True), "rivalNaN_split", "mask")
    run(out, W(copy=(0.5,), rule="nobody", rival_resp_nan=True), "rivalNaN_nobody", "mask")
    # ---- review 3: unknown event words stop; 1/2 coding refused; responses must agree with chosen_item
    df = W(copy=(0.3,))
    run(out, df.with_columns(response=pl.when(pl.col("response") > 0).then(pl.lit("listened"))
                             .otherwise(pl.lit("skipped"))), "event_listened", "EXIT")
    run(out, df.with_columns(response=pl.when(pl.col("response") > 0).then(pl.lit("selected"))
                             .otherwise(pl.lit("ignored"))), "event_selected", "EXIT")
    run(out, df.with_columns(response=pl.when(pl.col("response") > 0).then(pl.lit("listened"))
                             .otherwise(pl.lit("skipped"))), "event_listened_declared", "mask",
        ["--pos-words", "listened", "--neg-words", "skipped"])
    run(out, W(copy=(0.1,)).with_columns(response=pl.col("response") + 1), "response_1_2", "EXIT")
    run(out, W(copy=(0.1,), rule="nobody").with_columns(
        response=pl.when(pl.col("response") > 0).then(pl.lit("True")).otherwise(pl.lit("False"))),
        "response_TrueFalse_nobody", "mask+mnlclone")
    rng = np.random.default_rng(5)
    noisy = W(copy=(0.1, 0.1), rule="nobody")
    flip = rng.random(noisy.height) < 0.2
    run(out, noisy.with_columns(response=pl.Series(np.where(flip, 1 - noisy["response"].to_numpy(),
                                                            noisy["response"].to_numpy()))),
        "response_disagrees_chosen", "mask")
    # ---- review 4: latency rule needs flips of the speed order inside a rival pair
    run(out, W(copy=(0.5, 0.1), rule="rivalwins", lat_conf=True).drop("position"), "latconf_rivalwins_nopos", "mask")
    run(out, W(copy=(0.5, 0.1), rule="rivalwins", lat_conf=True), "latconf_rivalwins_pos", "mask")
    run(out, W(copy=(0.5, 0.1), rule="faster", lat_conf=True), "latconf_faster_noflip", "mask")
    # ---- review 5: values constant per item and not the reward
    df = W(copy=(0.1,))
    run(out, df.with_columns(value=pl.col("reward")), "value_is_reward", "mask")
    run(out, df.with_columns(value=pl.lit(1.0)), "value_const", "mask")
    run(out, df.with_columns(value=pl.when(pl.col("agent") == "self").then(pl.lit(2.0)).otherwise(pl.lit(1.0))),
        "value_per_agent", "mask")
    run(out, df.with_columns(value=1.0 + (pl.col("item_id") * 7919 % 100) / 10.0), "value_per_item", "mask+value")
    # ---- biased predictors never move the policy
    for um in ("U1", "U2"):
        for b in ("over", "flat", "inverted"):
            run(out, W(copy=(0.1,), umodel=um, pbias=b), f"{um}_p_{b}", "mask")
    # ---- own-only and renamed columns (t2)
    tw = W(copy=(0.95,), rule="nobody")
    own = tw.filter(pl.col("agent") == "self").with_columns(chosen_item=pl.lit(None, pl.Int64))
    run(out, own, "own_only_twin_nobody", "mask")
    run(out, own.drop("agent"), "own_only_noagent", "mask")
    run(out, own.with_columns(value=pl.col("reward")), "own_only_value_is_reward", "mask")
    run(out, tw.filter(pl.col("agent") == "self"), "own_only_with_chosen", "mask")
    run(out, tw.rename({"agent": "team"}), "renamed_agent", "EXIT")
    run(out, tw.rename({"agent": "team"}), "renamed_agent_mapped", "mask+mnlclone", ["--map", "team=agent"])
    run(out, tw.rename({"response": "clicked"}), "renamed_response", "EXIT")
    run(out, W(copy=(0.95,), users=500).drop("request_id"), "no_request_id_repeat_users", "EXIT")
    run(out, tw.rename({"agent": "Agent", "response": "RESPONSE"}), "uppercase_cols", "mask+mnlclone")
    run(out, W(copy=(0.1,)).with_columns(score=pl.lit(0.3), rank=pl.lit(1)), "extra_score_rank", "mask")
    d2 = W(copy=(0.95,)).with_columns(
        item_id=pl.format("it{}", pl.col("item_id")),
        chosen_item=pl.when(pl.col("chosen_item") >= 0).then(pl.format("it{}", pl.col("chosen_item")))
        .otherwise(pl.lit("none")), user_id=pl.format("u{}", pl.col("user_id")))
    run(out, d2, "string_ids_twin", "mask+mnlclone")
    run(out, d2, "string_ids_twin_csv", "mask+mnlclone", fmt="csv")
    # ---- review 8 / 9: empty, header-only, malformed json, our own output json in the folder
    run(out, "", "empty_csv", "EXIT", fmt="csv")
    run(out, "user_id,item_id,response\n", "header_only_csv", "EXIT", fmt="csv")
    run(out, "user_id,item_id,response\n1,2,1\nx\n", "bad_row_csv", "EXIT", fmt="csv")
    run(out, '{"user_id": 1, "item_id": ', "malformed_json", "EXIT", fmt="json")
    # a folder holding a release AND a diagnose report from an earlier run: the report must be ignored
    fd = os.path.join(out, "rerun_folder")
    os.makedirs(fd, exist_ok=True)
    W(copy=(0.1,)).write_parquet(os.path.join(fd, "r1.parquet"))
    for k in range(2):     # run twice: the second run sees the first run's json in the same folder
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rep = diagnose.main([fd, "--json", os.path.join(fd, "diag_out.json"), "--boot", "20", "--quiet"])
            got = rep["7_policy"]["policy"]["rung"]
        except SystemExit as e:
            got = f"EXIT {e}"[:80]
    RESULTS.append(("rerun_own_json_ignored", "mask", got, got == "mask", 0, ""))
    print(f"{'ok  ' if got == 'mask' else 'FAIL'} rerun_own_json_ignored             expect mask      got {got}")
    # ---- small samples
    run(out, W(copy=(0.1, 0.1), n_req=200), "n200", "mask")
    run(out, W(copy=(0.1, 0.1), n_req=30), "n30", "mask")
    run(out, W(copy=(0.95,), n_req=60, rule="nobody"), "nobody_n60", "mask")
    run(out, W(copy=(0.1,), n_rounds=3), "three_rounds", "mask")
    run(out, W(copy=(0.1,)).with_columns(p=pl.lit(None, pl.Float64)), "p_all_null", "mask")
    # ---- third review (r3.py), 9 Nov: positive controls must still switch
    W3 = world3
    run(out, W3(copy=(0.95, 0.1))[0], "r3_pos_twin95", "mask+mnlclone")
    run(out, W3(copy=(0.4, 0.4), rule="nobody")[0], "r3_pos_nobody", "mask+mnlclone")
    run(out, W3(copy=(0.4, 0.4), rule="faster")[0], "r3_pos_faster", "mask+r1fast")
    df = W3()[0]
    v = (np.arange(800) * 37 % 101) / 10.0
    run(out, df.with_columns(value=pl.Series(v[df["item_id"].to_numpy()])), "r3_pos_value", "mask+value")
    # r3-1: a split tie reported as response 0 for everyone, reward 0.5 -> not 'nobody'; no reward column -> '?'
    df = W3(copy=(0.4, 0.4))[0].with_columns(response=(pl.col("reward") >= 0.999).cast(pl.Float64))
    run(out, df, "r3_split_resp_solewin", "mask")
    run(out, df.drop("reward"), "r3_split_resp_solewin_noreward", "mask")
    # r3-2: our own rows seen as a rival (us/ + all/ folders; 'Self' vs 'self')
    df = W3()[0]
    allv = df.with_columns(agent=pl.when(pl.col("agent") == "self").then(pl.lit("TeamL")).otherwise(pl.col("agent")))
    run(out, {"us/r1": df.filter(pl.col("agent") == "self").drop("chosen_item"), "all/r1": allv},
        "r3_two_views_of_us", "EXIT")
    run(out, pl.concat([df, df.filter(pl.col("agent") == "self").with_columns(agent=pl.lit("Self"))]),
        "r3_label_case_dup", "mask")
    run(out, df.with_columns(agent=pl.when(pl.col("agent") == "self").then(pl.lit(" Self "))
                             .otherwise(pl.col("agent"))), "r3_label_whitespace", "mask")
    # r3-3: one heavy user (97% of requests) copied by a rival -> per-user rate ~0 -> mask
    df, O = W3(copy=(0.0, 0.1), heavy=0.97, n_req=8000, users=2000)
    uid = df["user_id"].to_numpy()[:8000]
    O[:, 1] = np.where(uid == 0, O[:, 0], O[:, 1])
    it = df["item_id"].to_numpy().copy()
    it[df["agent"].to_numpy() == "rival_A"] = O[:, 1]
    run(out, df.with_columns(item_id=pl.Series(it)), "r3_heavy_user_twin", "mask")
    # r3-4: no-offer sentinels (item_id -1) are not items and never collisions
    for nm, cp, frac in (("r3_no_offer_minus1", 0.05, 0.05), ("r3_no_offer_minus1_fewreal", 0.003, 0.15)):
        df = W3(copy=(cp, cp), pick_p=0.3)[0]
        to = np.random.default_rng(5).random(6000) < frac
        m = to[np.array([int(s[1:]) for s in df["request_id"].to_numpy()])]
        df = df.with_columns(item_id=pl.Series(np.where(m, -1, df["item_id"].to_numpy())),
                             chosen_item=pl.Series(np.where(m, -1, df["chosen_item"].to_numpy())),
                             response=pl.Series(np.where(m, 0.0, df["response"].to_numpy())),
                             reward=pl.Series(np.where(m, 0.0, df["reward"].to_numpy())))
        run(out, df, nm, "mask")
    run(out, W3(copy=(0.95, 0.1))[0].with_columns(item_id=pl.when(pl.col("agent") == "rival_B").then(None)
                                                  .otherwise(pl.col("item_id"))), "r3_null_item_rival", "mask+mnlclone")
    # latency that is really the user's time / rounded to ties (priority world): no faster switch
    df = W3(copy=(0.5, 0.5), rule="priority")[0]
    rr = df["response"].to_numpy()
    lat = np.where(rr > 0, np.random.default_rng(3).uniform(0.5, 2, len(rr)),
                   np.random.default_rng(4).uniform(1.5, 10, len(rr)))
    run(out, df.with_columns(latency=pl.Series(lat)), "r3_latency_is_user_time", "mask")
    run(out, df.with_columns(latency=(pl.col("latency") * 1.2).floor()), "r3_latency_ties_rounded", "mask")
    run(out, df.with_columns(latency=pl.Series([f"2026-11-14T10:00:{x:09.6f}" for x in df["latency"].to_numpy()])),
        "r3_latency_iso_strings", "EXIT")
    # request ids restarting each round; mixed own-only + release=all files; our label changing between rounds
    a1, b1 = W3(seed=1)[0], W3(seed=2)[0].with_columns(round=pl.lit(2, pl.Int64))
    run(out, {"r1": a1, "r2": b1}, "r3_dup_rid_across_rounds", "mask")
    run(out, {"r1": a1.filter(pl.col("agent") == "self").drop("agent"),
              "r2": b1.with_columns(request_id=pl.col("request_id") + "_2")}, "r3_mixed_agent_column", "EXIT")
    b2 = W3(seed=2, rule="nobody")[0].with_columns(
        round=pl.lit(2, pl.Int64), request_id=pl.col("request_id") + "_2",
        agent=pl.when(pl.col("agent") == "self").then(pl.lit("TeamL")).otherwise(pl.col("agent")))
    run(out, {"r1": a1, "r2": b2}, "r3_label_changes", "mask")
    # categorical / enum columns
    df = W3(copy=(0.95, 0.1))[0]
    run(out, df.with_columns(agent=pl.col("agent").cast(pl.Categorical),
                             item_id=pl.col("item_id").cast(pl.Utf8).cast(pl.Categorical),
                             chosen_item=pl.col("chosen_item").cast(pl.Utf8).cast(pl.Categorical),
                             response=pl.when(pl.col("response") > 0).then(pl.lit("click")).otherwise(pl.lit("skip"))
                             .cast(pl.Categorical)), "r3_categorical_twin95", "mask+mnlclone")
    run(out, df.with_columns(agent=pl.col("agent").cast(pl.Enum(["self", "rival_A", "rival_B"]))),
        "r3_enum_agent_twin95", "mask+mnlclone")
    # r3-5: values mostly missing, negative, or never repeated per item
    df = W3()[0]
    vr = np.random.default_rng(1).normal(0, 1, 800)
    it = df["item_id"].to_numpy()
    run(out, df.with_columns(value=pl.Series(np.where(it < 8, vr[it], np.nan))), "r3_value_mostly_nan", "mask")
    run(out, df.with_columns(value=pl.Series(-np.abs(vr[it]))), "r3_value_negative", "mask")
    dfu = W3(n_items=10_000_000, copy=(0.0, 0.0))[0]
    run(out, dfu.with_columns(value=pl.Series(np.random.default_rng(2).exponential(1, dfu.height))),
        "r3_value_vacuous_unique_items", "mask")
    # size: a real nobody world with 1% copies still switches; the split twin of it does not
    run(out, W3(n_req=60000, n_items=200000, copy=(0.01, 0.01), rule="nobody", users=20000)[0],
        "r3_big_60k_nobody_1pct", "mask+mnlclone")
    run(out, W3(n_req=60000, n_items=200000, copy=(0.01, 0.01), users=20000)[0], "r3_big_60k_split_1pct", "mask")
    # ---- fourth review (r4.py / r4b.py), 9 Nov
    # r4-1: reward stored as integer points: a split tie becomes response 1, reward 0 -> '?', no candidate
    run(out, W3(copy=(0.4, 0.4))[0].with_columns(reward=pl.col("reward").floor().cast(pl.Int64)),
        "r4_int_reward_split", "mask")
    run(out, W3(n_req=8000, copy=(0.4, 0.4))[0].with_columns(reward=pl.col("reward").floor().cast(pl.Int64)),
        "r4_int_reward_split_8000", "mask")
    # r4-2: the twin denominator is ALL our requests: a rival present on 10% of requests is no twin
    df = W3(n_req=20000, copy=(0.95, 0.1))[0]
    keep = np.random.default_rng(9).random(20000) < 0.10
    q = np.array([int(s[1:]) for s in df["request_id"].to_numpy()])
    drop = (df["agent"].to_numpy() == "rival_A") & ~keep[q]
    run(out, df.filter(pl.Series(~drop)), "r4_partial_presence_norow", "mask")
    run(out, df.with_columns(item_id=pl.Series(np.where(drop, -1, df["item_id"].to_numpy()))),
        "r4_partial_presence_minus1", "mask")
    # r4-3: a rival copying 60% of requests independently; with few heavy users the per-user majority vote was ~1
    run(out, W3(n_req=20000, copy=(0.6, 0.1), users=110)[0], "r4_copy60_110users", "mask")
    run(out, W3(n_req=12000, copy=(0.6, 0.1), users=300)[0], "r4_copy60_300users", "mask")
    run(out, W3(n_req=12000, copy=(0.55, 0.1), users=150)[0], "r4_copy55_150users", "mask")
    # r4-5: the twin rate is the LATEST round's: a twin in rounds 1-2 that stopped in round 3 -> no candidate
    d = {f"r{r}": W3(copy=(c, 0.1), seed=r, users=2000)[0].with_columns(round=pl.lit(r, pl.Int64))
         for r, c in ((1, 0.95), (2, 0.95), (3, 0.05))}
    run(out, d, "r4_stale_twin", "mask")
    d = {f"r{r}": W3(copy=(c, 0.1), seed=r, users=2000)[0].with_columns(round=pl.lit(r, pl.Int64))
         for r, c in ((1, 0.05), (2, 0.95))}
    run(out, d, "r4_new_twin_latest_round", "mask+mnlclone")
    # r4-4: csv with chosen 'none' (string column) vs numeric item ids: ids compare equal after normalisation
    df = W3(copy=(0.4, 0.4), rule="nobody")[0]
    run(out, df.with_columns(chosen_item=pl.when(pl.col("chosen_item") < 0).then(pl.lit("none"))
                             .otherwise(pl.col("chosen_item").cast(pl.Utf8))), "r4_csv_none_chosen_nobody",
        "mask+mnlclone", fmt="csv")
    df = W3(copy=(0.95, 0.1))[0]
    run(out, df.with_columns(chosen_item=pl.when(pl.col("chosen_item") < 0).then(pl.lit("none"))
                             .otherwise(pl.col("chosen_item").cast(pl.Utf8))), "r4_csv_none_chosen_twin",
        "mask+mnlclone", fmt="csv")
    run(out, df.with_columns(item_id=pl.col("item_id").cast(pl.Float64),
                             chosen_item=pl.when(pl.col("chosen_item") < 0).then(pl.lit("none"))
                             .otherwise(pl.col("chosen_item").cast(pl.Utf8))), "r4_csv_float_items_twin",
        "mask+mnlclone", fmt="csv")
    # rival names nulled and only one random rival shown per request: no twin
    df = W3(copy=(0.95, 0.1, 0.1))[0]
    show = np.random.default_rng(4).integers(0, 3, 6000)
    q = np.array([int(s[1:]) for s in df["request_id"].to_numpy()])
    idx = np.array([{"rival_A": 0, "rival_B": 1, "rival_C": 2}.get(x, -1) for x in df["agent"].to_numpy()])
    keep = (idx < 0) | (idx == show[q])
    run(out, df.filter(pl.Series(keep)).with_columns(
        agent=pl.when(pl.col("agent") == "self").then(pl.lit("self")).otherwise(pl.lit(None))),
        "r4_agent_null_one_rival", "mask")
    # ---- fifth review (winston, PR #45 @ ae2c481, venue_breaktests/diag_cases.py), decision #46: advisory only
    rng = np.random.default_rng(0)
    rows = []
    for q in range(6000):         # fastest wins, speed order flips, but bot rivals: we collide on ~15% only
        items = rng.integers(0, 500, 3)
        if rng.random() < 0.15:
            items[1] = items[0]
        if rng.random() < 0.10:
            items[2] = items[1]
        lat = rng.gamma(2.0, [0.5, 0.4, 0.6])
        chosen = int(items[rng.integers(0, 3)]) if rng.random() < 0.6 else -1
        holders = [i for i in range(3) if items[i] == chosen]
        win = min(holders, key=lambda i: lat[i]) if holders else None
        for i, ag in enumerate(["self", "rival_A", "rival_B"]):
            rows.append(dict(request_id=f"q{q}", user_id=q, round=1, agent=ag, item_id=int(items[i]),
                             response=int(win == i), reward=float(win == i), chosen_item=chosen, latency=float(lat[i])))
    run(out, pl.DataFrame(rows), "r5_fastest_bots", "mask")          # was SWITCH r0; no candidate (collisions 15%)
    rng = np.random.default_rng(1)
    rows = []
    pop = rng.zipf(1.6, 500).astype(float)
    for q in range(6000):         # 'value' = each item's play count: passes every automatic test, is not scored
        items = rng.choice(500, 3, replace=False, p=pop / pop.sum())
        chosen = int(items[rng.integers(0, 3)]) if rng.random() < 0.5 else -1
        for i, ag in enumerate(["self", "rival_A", "rival_B"]):
            rows.append(dict(request_id=f"q{q}", user_id=q, round=1, agent=ag, item_id=int(items[i]),
                             response=int(items[i] == chosen), chosen_item=chosen, value=float(pop[items[i]])))
    run(out, pl.DataFrame(rows), "r5_value_is_popularity", "mask+value")   # policy mask; a CANDIDATE a human rejects
    # a faster-wins world against clones: a candidate r1 --fast (never r0, never the policy)
    run(out, W3(copy=(0.9, 0.1), rule="faster")[0], "r5_fastest_clones", "mask+r1fast")
    n_fail = sum(not r[3] for r in RESULTS)
    print(f"\nADVERSARIAL {'PASS' if n_fail == 0 else 'FAIL'} ({len(RESULTS) - n_fail}/{len(RESULTS)} cases as expected)")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
