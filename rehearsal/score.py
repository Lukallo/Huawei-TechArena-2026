#!/usr/bin/env python3
"""Score a submission folder the way we expect the venue to: run its predict.py on the round's test data in a fresh
process with a hard time limit (SIGKILL at the limit by default; --grace N gives SIGTERM and N s to flush), then score
WHATEVER complete rows were written by then. All processes the run started are killed afterwards, including ones
that detached with setsid (found by a per-run token in their environment).

  python rehearsal/score.py SUB_DIR --round 1 --data ~/rehearsal_data [--limit 300] [--cores 8] [--curve 10,30,60]

Contract (same as we plan for the venue): `cd SUB_DIR && python predict.py --test TEST.csv --out OUT_FILE`.
  rowid_prob    OUT_FILE = csv "rowid,predicted_probability"; missing rows count as the WORST score (below all others).
  event_ranked  OUT_FILE = csv "event_id,item_ids" (space-separated, best first); missing events and missing items
                are appended in the worst order (positives last).
The time limit includes imports and model loading. --cores pins the run with taskset to mimic a smaller VM.
Every run appends a line to DATA/scores.tsv.
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toolkit.valid import AUC, GroupRank  # noqa: E402


def run(sub_dir, test, out, limit, cores, grace=0.0, fmt="rowid_prob"):
    """Run predict.py with a hard limit. At the limit the output is frozen: by default (grace=0) we score the file
    exactly as it was at that instant (SIGKILL semantics, the conservative reading of the venue rule). With grace>0,
    the process gets SIGTERM and `grace` seconds to flush, and what it writes in that time counts."""
    cmd = [sys.executable, "predict.py", "--test", os.path.abspath(test), "--out", out]
    if cores and _have("taskset"):
        cmd = ["taskset", "-c", f"0-{cores - 1}"] + cmd
    token = uuid.uuid4().hex
    env = dict(os.environ, OMP_NUM_THREADS=str(cores or ""), N_THREADS=str(cores or ""), TIME_LIMIT_S=str(limit),
               REHEARSAL_RUN=token, OUT_FORMAT=fmt)
    t = time.monotonic()
    p = subprocess.Popen(cmd, cwd=sub_dir, env=env, start_new_session=True)
    status = "ok"
    try:
        p.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        if grace <= 0:
            status = "KILL@limit"
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        else:
            status = "TERM"
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                status = "KILL"
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
    el = time.monotonic() - t
    if status == "ok" and p.returncode != 0:
        status = f"exit{p.returncode}"
    # nothing the run started may outlive it (it would write late rows or eat CPU in the next curve point)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    n = _kill_token(token)
    if n:
        status += f"+killed{n}stray"
    return el, status


def _kill_token(token):
    """SIGKILL every process whose environment carries REHEARSAL_RUN=token (catches setsid'd children)."""
    needle = f"REHEARSAL_RUN={token}".encode()
    killed = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                if needle in f.read().split(b"\0"):
                    os.kill(int(pid), signal.SIGKILL)
                    killed += 1
        except (OSError, ProcessLookupError):
            pass
    return killed


def _have(prog):
    return any(os.access(os.path.join(d, prog), os.X_OK) for d in os.environ.get("PATH", "").split(os.pathsep))


def _rows(path):
    """Parse a possibly truncated csv: skip the header, any malformed line, and a last line without its newline
    (it may be cut mid-number: "9.9" of "9.9e-05")."""
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        text = f.read()
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
    out = []
    for i, row in enumerate(csv.reader(text.splitlines())):
        if i == 0 or len(row) != 2:
            continue
        out.append(row)
    return out


def score_rowid(labels, path):
    pred = {}
    for rid, v in _rows(path):
        try:
            x = float(v)
            if np.isfinite(x):
                pred[rid] = x
        except ValueError:
            pass
    rid = labels["rowid"]
    have = np.array([r in pred for r in rid])
    s = np.array([pred.get(r, 0.0) for r in rid])
    if have.any():
        s[~have] = s[have].min() - 1.0          # missing = worst
    else:
        s[:] = 0.0
    return AUC(labels["clicked"], s)(), int(have.sum())


def score_ranked(labels, path):
    rank = {}
    for ev, items in _rows(path):
        rank[ev] = items.split()
    y, s, g = labels["clicked"], np.zeros(len(labels["rowid"])), labels["event_id"]
    have_ev = 0
    for idx in _group_idx(g):
        ev = g[idx[0]]
        order = rank.get(ev, [])
        have_ev += ev in rank
        pos = {it: len(order) - k for k, it in enumerate(order)}      # higher = better
        for j in idx:
            s[j] = pos.get(labels["item_id"][j], -1.0)                 # unlisted items tie at the bottom
    # GroupRank breaks ties pessimistically (positives last), so missing items/events score worst
    return GroupRank(y, s, g, "ndcg@10")(), have_ev


def _group_idx(g):
    o = np.argsort(g, kind="stable")
    gs = g[o]
    cut = np.flatnonzero(gs[1:] != gs[:-1]) + 1
    return np.split(o, cut)


def load_labels(data, r):
    rows = list(csv.DictReader(open(os.path.join(data, ".hidden", f"round{r}_labels.csv"))))
    return {"rowid": np.array([x["rowid"] for x in rows]), "event_id": np.array([x["event_id"] for x in rows]),
            "item_id": np.array([x["item_id"] for x in rows]), "clicked": np.array([int(x["clicked"]) for x in rows])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sub_dir")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=float, default=None, help="seconds; default = the round's limit")
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--curve", default="", help="comma-separated limits to re-run for the score-vs-runtime curve")
    ap.add_argument("--tag", default="")
    ap.add_argument("--grace", type=float, default=0.0,
                    help="seconds after SIGTERM whose writes still count (default 0 = SIGKILL at the limit)")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.data, "rounds.json")))[str(a.round)]
    labels = load_labels(a.data, a.round)
    test = os.path.join(a.data, f"round{a.round}", "test.csv")
    if not os.path.exists(test):  # not released yet (agent reference runs): use the hidden copy
        test = os.path.join(a.data, ".hidden", "rounds", f"round{a.round}", "test.csv")
    limits = [float(x) for x in a.curve.split(",") if x] or [a.limit or meta["limit_s"]]
    n_units = len(labels["rowid"]) if meta["fmt"] == "rowid_prob" else len(set(labels["event_id"]))
    for lim in limits:
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "preds.csv")
            el, status = run(a.sub_dir, test, out, lim, a.cores, a.grace, meta["fmt"])
            sc, got = (score_rowid if meta["fmt"] == "rowid_prob" else score_ranked)(labels, out)
            if got == 0:  # nothing parsed: wrong format / empty / crashed. Never report this as "ok"
                status = "NO_VALID_ROWS:" + status
                sc = float("nan")
        line = [time.strftime("%Y-%m-%dT%H:%M:%S"), a.round, meta["metric"], lim, a.cores, os.path.abspath(a.sub_dir),
                a.tag, f"{sc:.6f}", f"{got}/{n_units}", f"{el:.1f}", status]
        print("\t".join(map(str, line)))
        with open(os.path.join(a.data, "scores.tsv"), "a") as f:
            f.write("\t".join(map(str, line)) + "\n")


if __name__ == "__main__":
    main()
