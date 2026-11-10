#!/usr/bin/env python3
"""Check a submission bundle: audit, md5 manifest, and a timed dry run in an isolated FRESH process under the limit.

  python venue/check.py SUB [--limit S] [--data DIR] [--feedback FB.parquet] [--n-req N] [--cores N]
                            [--no-importtime] [--allow-pickle] [--no-scores]

1. Audit (readiness A7/C2): every file listed with its size and kind. FAIL on data files (.parquet .csv .tsv .jsonl
   .feather .arrow .zip .gz ...: training data never ships), on pickles (.pkl .joblib: native model formats only,
   --allow-pickle to override), on symlinks, on .py syntax errors, and on absolute paths or the build data path
   inside code/config (bundles use relative paths only).
2. MANIFEST.md5 written into the bundle (md5 of every other file); the md5 of MANIFEST.md5 = the bundle md5.
3. The bundle is COPIED to $VENUE_WORK/check/<name>/sub and run (readiness C1):
     env -i (PATH=/usr/bin:/bin, HOME=<scratch>, LANG, TIME_LIMIT_S, CUDA_VISIBLE_DEVICES= : CPU only),
     from a DIFFERENT cwd (python /abs/sub/agent.py), inputs in a scratch dir,
     without network (`unshare -n`, else `unshare -rn`; if neither works: a WARNING and the run has network),
     fresh process group, SIGKILL at the limit (the limit includes imports), stray processes killed by token.
   Requests = DATA/dev_requests.jsonl, or exactly N built from the history (--n-req; users resampled if needed).
   Offers are parsed with phase2/market/sim.parse_offers (the market's own rules).
   An audit hook (sys.addaudithook on open / os.listdir / os.scandir, no root needed) refuses any file access
   outside the scratch copy, its inputs, the python installation, /usr /proc /dev /etc /sys: FAIL if it fired.
   (Subprocesses the agent starts are not covered by the hook.)
4. Gate (red-team item 4): PASS iff status ok, every request has a valid offer, wall <= 0.5 x limit and (for agents
   that report it) >= 90% of users got the model's offer. WARN if it finishes but misses one of those or runs
   without network isolation. FAIL otherwise.
5. Import costs: a second run with PYTHONPROFILEIMPORTTIME=1 (= python -X importtime), top modules reported.
6. One line appended to $VENUE_WORK/scores.tsv: bundle, md5, rung, limit, check result (score column left empty for
   the organisers' number).
0. Refuses (CHECK FAIL, one line) a bundle a build is still writing: SUB.partial or the hidden .SUB.reserved exists,
   or SUB is empty. A finished bundle appears only by an atomic rename after BUILD.json is written.
Exit 0 = PASS or WARN, 1 = FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import py_compile
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, os.path.join(REPO, "phase2", "market")]
WORK = os.environ.get("VENUE_WORK", os.path.expanduser("~/venue_work"))

DATA_EXT = {".parquet", ".pq", ".csv", ".tsv", ".jsonl", ".ndjson", ".feather", ".arrow", ".zip", ".gz", ".tgz",
            ".bz2", ".xz", ".h5", ".hdf5", ".db", ".sqlite"}
PICKLE_EXT = {".pkl", ".pickle", ".joblib"}
MODEL_EXT = {".cbm", ".ubj", ".pt", ".pth", ".safetensors", ".onnx", ".npz", ".npy", ".meta"}
CODE_EXT = {".py"}
GUARD = r"""# venue check guard: run agent.py with an audit hook that refuses file access outside the allowed roots.
import os, sys
_allow = [p for p in os.environ.pop("VENUE_GUARD_ALLOW", "").split(os.pathsep) if p]
_log = os.environ.pop("VENUE_GUARD_LOG", "")
import sysconfig
for _k in ("stdlib", "platstdlib", "purelib", "platlib"):
    _allow.append(sysconfig.get_paths().get(_k, ""))
_allow += [sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, "/usr", "/proc", "/dev", "/etc", "/sys"]
_allow = sorted({os.path.realpath(p) for p in _allow if p})


def _ok(path):
    if isinstance(path, int):
        return True
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    p = os.path.realpath(os.path.abspath(path))
    return any(p == a or p.startswith(a.rstrip(os.sep) + os.sep) for a in _allow)


def _hook(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args and args[0] is not None and not _ok(args[0]):
        msg = f"{event} {args[0]!r}"
        if _log:
            with open(_log, "a") as f:
                f.write(msg + "\n")
        raise PermissionError(f"venue check: access outside the bundle and its inputs: {msg}")


sys.addaudithook(_hook)
agent = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(agent)
import runpy  # noqa: E402
runpy.run_path(agent, run_name="__main__")
"""

THREAD_VARS = ("N_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "MKL_NUM_THREADS",
               "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
ABS_PATH = re.compile(r"""['"](/(home|root|tmp|mnt|data|Users|workspace|scratch|media)/[^'"]*)['"]""")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scratch_dir(work, sub, prefix=""):
    """Per-invocation scratch folder: <basename>_<hash of the absolute bundle path>_<utc time>_<pid>, so checks of
    a/r0 and b/r0, or two checks of the same bundle running at once, never share files."""
    tag = hashlib.md5(os.path.abspath(sub).encode()).hexdigest()[:6]
    d = os.path.join(work, "check", f"{prefix}{os.path.basename(sub)}_{tag}_{time.strftime('%H%M%S', time.gmtime())}"
                     f"_{os.getpid()}")
    os.makedirs(d)
    return d


def kind_of(rel):
    ext = os.path.splitext(rel)[1].lower()
    base = os.path.basename(rel)
    if ext in DATA_EXT:
        return "DATA"
    if ext in PICKLE_EXT:
        return "PICKLE"
    if ext in CODE_EXT:
        return "code"
    if ext in MODEL_EXT or base.startswith("model_"):
        return "model"
    if ext == ".json":
        return "config"
    return "other"


def audit(sub, data_dir, allow_pickle):
    """Returns (rows [(rel, size, kind)], problems, warns)."""
    rows, problems, warns = [], [], []
    for root, dirs, fs in os.walk(sub):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in fs:
            p = os.path.join(root, f)
            rel = os.path.relpath(p, sub)
            if rel == "MANIFEST.md5":
                continue
            if os.path.islink(p):
                problems.append(f"symlink {rel} (copy the file instead)")
                continue
            k = kind_of(rel)
            rows.append((rel, os.path.getsize(p), k))
            if k == "DATA":
                problems.append(f"data file {rel}: training/eval data must never be in a bundle")
            if k == "PICKLE" and not allow_pickle:
                problems.append(f"pickle {rel}: ship native model formats (.cbm / xgb .json / lgb .txt / "
                                f"torch state_dict / npz) or pass --allow-pickle")
            if k == "code":
                try:
                    py_compile.compile(p, cfile=os.path.join(WORK, "tmp", f"pyc_check_{os.getpid()}.pyc"), doraise=True)
                except py_compile.PyCompileError as e:
                    problems.append(f"syntax error in {rel}: {e.msg.strip()[:200]}")
            if k in ("code", "config") and rel != "BUILD.json" and os.path.getsize(p) < (5 << 20):
                text = open(p, errors="replace").read()
                m = ABS_PATH.search(text)
                if m:   # entry point and configs: hard fail; copied libraries: note (e.g. a demo's output path)
                    msg = f"absolute path {m.group(1)!r} in {rel}: use paths relative to agent.py"
                    (problems if rel == "agent.py" or k == "config" else warns).append(msg)
                if data_dir and data_dir in text:
                    problems.append(f"{rel} refers to the build data dir {data_dir}: no training data at inference")
    big = [r for r in rows if r[1] > (1 << 30)]
    for r in big:
        warns.append(f"large file {r[0]} {r[1] / 1e9:.1f} GB (upload size limit unknown)")
    return rows, problems, warns


def write_manifest(sub, rows):
    lines = [f"{md5(os.path.join(sub, rel))}  {rel}" for rel, _, _ in sorted(rows)]
    path = os.path.join(sub, "MANIFEST.md5")
    tmp = f"{path}.tmp{os.getpid()}"            # unique: two checks of the same bundle may run at once
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)
    return md5(path)


_NETNS = None


def netns_prefix():
    """['unshare','-n'] or ['unshare','-rn'] if this box allows it, else [] (cached)."""
    global _NETNS
    if _NETNS is None:
        _NETNS = []
        if shutil.which("unshare"):
            for pre in (["unshare", "-n"], ["unshare", "-rn"]):
                try:
                    if subprocess.run(pre + ["true"], capture_output=True, timeout=5).returncode == 0:
                        _NETNS = pre
                        break
                except (OSError, subprocess.TimeoutExpired):
                    pass
    return _NETNS


def run_isolated(sub, req, hist, fb, out, limit, cores, log, cw, extra_env=None):
    """Run sub/agent.py like the organisers might: env -i, other cwd, CPU only, no network, SIGKILL at limit."""
    from rehearsal.score import _kill_token
    home = os.path.join(cw, "home")
    elsewhere = os.path.join(cw, "cwd")
    os.makedirs(home, exist_ok=True)
    os.makedirs(elsewhere, exist_ok=True)
    token = uuid.uuid4().hex
    env = ["PATH=/usr/bin:/bin", f"HOME={home}", "LANG=C.UTF-8", "CUDA_VISIBLE_DEVICES=",
           f"TIME_LIMIT_S={limit:g}", f"REHEARSAL_RUN={token}", f"TMPDIR={home}"]
    if cores:
        env += [f"{v}={cores}" for v in THREAD_VARS]   # every pool: polars/rayon ignore OMP_NUM_THREADS
        env += ["_RJEM_MALLOC_CONF=background_thread:false"]   # polars jemalloc: no per-CPU purge threads
    env += [f"{k}={v}" for k, v in (extra_env or {}).items()]
    guard = os.path.join(cw, "guard.py")
    if not os.path.exists(guard):
        with open(guard, "w") as f:
            f.write(GUARD)
    env += [f"VENUE_GUARD_ALLOW={cw}", f"VENUE_GUARD_LOG={os.path.join(cw, 'guard_violations.txt')}"]
    cmd = netns_prefix() + ["env", "-i"] + env + [sys.executable, guard, os.path.join(sub, "agent.py"),
                                                  "--requests", req, "--history", hist, "--feedback", fb,
                                                  "--out", out]
    if os.path.exists(out):
        os.remove(out)
    status = "ok"
    with open(log, "w") as lf:
        t = time.monotonic()
        p = subprocess.Popen(cmd, cwd=elsewhere, start_new_session=True, stdout=lf, stderr=subprocess.STDOUT)
        try:
            p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            status = "KILL@limit"
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        el = time.monotonic() - t
    if status == "ok" and p.returncode != 0:
        status = f"exit{p.returncode}"
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    n = _kill_token(token)
    if n:
        status += f"+killed{n}stray"
    return el, status


def synth_requests(hist_path, n, path):
    """Exactly n requests, 1 h after the history ends, each with a user's last 20 clicks. Up to the number of users
    in the history they are distinct real users; beyond that, users are sampled WITH replacement and their histories
    reused under new user ids (one request per user id, as the market requires). Returns (n, n_cloned)."""
    import numpy as np
    import polars as pl
    h = pl.read_parquet(hist_path)
    h = h.filter(pl.col("user_id").is_not_null() & pl.col("item_id").is_not_null())
    if h["timestamp"].dtype.is_temporal():
        h = h.with_columns(pl.col("timestamp").dt.epoch("s"))
    if "clicked" in h.columns:
        h = h.filter(pl.col("clicked").cast(pl.Int8) == 1)
    t = int(h["timestamp"].max()) + 3600
    cl = h.sort(["user_id", "timestamp"]).group_by("user_id", maintain_order=True) \
        .agg(pl.col("item_id").tail(20), pl.col("timestamp").tail(20))
    users = sorted(pl.read_parquet(hist_path, columns=["user_id"])["user_id"].drop_nulls().unique().to_list())
    numeric = all(isinstance(u, (int, float)) and float(u).is_integer() for u in users)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(users), min(n, len(users)), replace=False)
    extra = rng.choice(len(users), max(0, n - len(users)), replace=True)
    next_id = int(max(users)) + 1 if numeric else 0
    hh = {u: (i, s) for u, i, s in cl.iter_rows()}
    with open(path, "w") as f:
        for k, j in enumerate(np.r_[np.sort(pick), extra]):
            src = users[int(j)]
            if k < len(pick):
                uid = int(src) if numeric else src
            else:
                uid = next_id + k - len(pick) if numeric else f"{src}~{k}"
            i, s = hh.get(src, ([], []))
            i = [int(x) if isinstance(x, float) and x.is_integer() else x for x in i]
            f.write(json.dumps({"request_id": f"chk_{k:07d}", "round": 1, "user_id": uid, "timestamp": t,
                                "history_item_ids": i, "history_timestamps": [int(x) for x in s]}) + "\n")
    return len(pick) + len(extra), len(extra)


def import_report(log_path, top=8):
    rows = []
    pat = re.compile(r"import time:\s+(\d+)\s+\|\s+(\d+)\s+\|(\s+)(\S+)")
    for line in open(log_path, errors="replace"):
        m = pat.match(line)
        if m and len(m.group(3)) == 1:                 # top-level imports only (nested ones are indented)
            rows.append((int(m.group(2)) / 1e6, m.group(4)))
    rows.sort(reverse=True)
    return sum(r[0] for r in rows), rows[:top]


def _key(v):
    """Id in its original form, as a string key (whole floats as ints): ints and strings both work."""
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v)


def parse_offers_any(path, users, item_keys, n_items):
    """sim.parse_offers rules in the ORIGINAL id space (string ids allowed): complete lines only, an optional header,
    first valid line per user counts; an item is valid if the catalogue (else the history) has it, or it is an int in
    0..n_items-1. Returns ({user: (item, None, None)}, n_invalid)."""
    import csv
    got, bad = {}, 0
    if not os.path.exists(path):
        return got, bad
    text = open(path, newline="", errors="replace").read()
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
    for k, row in enumerate(csv.reader(text.splitlines())):
        if not row or (k == 0 and row[0].strip().lower() == "user_id"):
            continue
        if len(row) < 2:
            bad += 1
            continue
        u, i = row[0].strip(), row[1].strip()
        try:
            u = _key(float(u)) if u.replace(".", "", 1).lstrip("-").isdigit() else u
            i = _key(float(i)) if i.replace(".", "", 1).lstrip("-").isdigit() else i
        except ValueError:
            pass
        ok_item = i in item_keys or (i.lstrip("-").isdigit() and 0 <= int(i) < n_items)
        if u not in users or not ok_item or u in got:
            bad += 1
            continue
        got[u] = (i, None, None)
    return got, bad


def model_share(log_path):
    """Share of users whose offer came from a stage after the first (fallback) one, from the agent's
    'rows by stage {...}' line (gbdt_agent.py); None if the agent prints no such line."""
    import ast
    try:
        txt = open(log_path, errors="replace").read()
    except OSError:
        return None
    m = re.findall(r"rows by stage (\{[^}]*\})", txt)
    if not m:
        return None
    d = ast.literal_eval(m[-1])
    tot = sum(d.values())
    return (tot - list(d.values())[0]) / tot if tot else None


def append_scores(row):
    path = os.path.join(WORK, "scores.tsv")
    cols = ["utc", "bundle", "bundle_md5", "rung", "limit_s", "check", "wall_s", "coverage", "model_share",
            "isolation", "path", "score", "note"]
    new = not os.path.exists(path)
    with open(path, "a") as f:
        if new:
            f.write("\t".join(cols) + "\n")
        f.write("\t".join(str(row.get(c, "")) for c in cols) + "\n")
    return path


def incomplete(sub):
    """Why SUB is not a finished bundle (a build is still writing it), or '' if it is. A build writes SUB.partial,
    BUILD.json last, then renames it to SUB; run.sh --round reserves the name as a hidden .SUB.reserved first."""
    base, parent = os.path.basename(sub), os.path.dirname(sub)
    if base.endswith((".partial", ".reserved")):
        return "this is a build's work folder, not a bundle: check the folder without the suffix once its build is DONE"
    if os.path.exists(sub + ".partial") or os.path.exists(os.path.join(parent, "." + base + ".reserved")):
        return (f"a build is still writing it ({base}.partial or .{base}.reserved exists): wait for the build's "
                f"status DONE exit=0, then check again (no build running? delete those leftovers and rebuild)")
    if os.path.isdir(sub) and not os.listdir(sub):
        return "the folder is empty (a reserved name whose build has not finished or failed): wait for DONE or rebuild"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sub")
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--feedback", default=None)
    ap.add_argument("--n-req", type=int, default=0, help="build exactly N requests from the history")
    ap.add_argument("--cores", type=int, default=int(os.environ.get("N_THREADS") or 0),
                    help="threads for the agent (all thread-pool variables); default N_THREADS")
    ap.add_argument("--no-importtime", action="store_true")
    ap.add_argument("--allow-pickle", action="store_true")
    ap.add_argument("--no-scores", action="store_true", help="do not append to $VENUE_WORK/scores.tsv")
    a = ap.parse_args()
    import sim
    sub = os.path.abspath(a.sub.rstrip("/"))
    name = os.path.basename(sub)
    print(f"== check {sub}")
    os.makedirs(os.path.join(WORK, "tmp"), exist_ok=True)
    busy = incomplete(sub)
    if busy:
        print(f"CHECK FAIL: {name}: incomplete bundle, {busy}")
        return 1
    if not os.path.isfile(os.path.join(sub, "agent.py")):
        print(f"CHECK FAIL: {name}: agent.py missing")
        return 1
    meta, warns = {}, []
    if os.path.exists(os.path.join(sub, "BUILD.json")):
        meta = json.load(open(os.path.join(sub, "BUILD.json")))
        if meta.get("stub"):
            warns.append(f"stub: requested {meta['requested_rung']}, built {meta['built_rung']}")
    else:
        warns.append("no BUILD.json (not built by venue/run.sh)")
    limit = float(a.limit or meta.get("limit_s") or 60.0)
    data = a.data or meta.get("data_dir")
    rung = meta.get("built_rung", "?")
    score_row = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "bundle": name, "rung": rung,
                 "limit_s": f"{limit:g}", "path": sub}

    def finish(verdict, why, **kw):
        for w in warns:
            print("note:", w)
        print(f"CHECK {verdict}: {name}: {why.strip()}")
        if not a.no_scores:
            score_row.update(check=verdict, note=why.strip()[:120], **kw)
            print(f"scores: line appended to {append_scores(score_row)}")
        return 1 if verdict == "FAIL" else 0

    # 1) audit + 2) manifest
    rows, problems, w2 = audit(sub, os.path.abspath(data) if data else None, a.allow_pickle)
    warns += w2
    total = sum(r[1] for r in rows)
    print(f"audit: {len(rows)} files, {total / 1e6:.2f} MB, rung {rung}"
          f"{' (requested ' + meta['requested_rung'] + ')' if meta.get('stub') else ''}")
    for rel, size, k in sorted(rows, key=lambda r: -r[1])[:12]:
        print(f"   {k:7s} {size / 1e6:9.3f} MB  {rel}")
    if problems:
        for p in problems:
            print("   !!", p)
        return finish("FAIL", f"audit: {problems[0]}" + (f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""))
    bmd5 = write_manifest(sub, rows)
    score_row["bundle_md5"] = bmd5
    print(f"manifest: {os.path.join(sub, 'MANIFEST.md5')} ({len(rows)} files), bundle md5 {bmd5}")

    # 3) inputs in a scratch dir
    if not data:
        return finish("FAIL", "no data dir (pass --data DIR with history.parquet)")
    if not os.path.isfile(os.path.join(data, "history.parquet")) and os.path.isfile(
            os.path.join(data, "public", "history.parquet")):
        data = os.path.join(data, "public")
    cw = scratch_dir(WORK, sub)
    inp = os.path.join(cw, "inputs")
    os.makedirs(inp)
    hist = os.path.join(inp, "history.parquet")
    shutil.copy(os.path.join(data, "history.parquet"), hist)
    req = os.path.join(inp, "requests.jsonl")
    dev = os.path.join(data, "dev_requests.jsonl")
    if a.n_req or not os.path.exists(dev):
        n, n_clone = synth_requests(hist, a.n_req or 1000, req)
        print(f"requests: N={n} built from the history ({n - n_clone} distinct users"
              f"{f', {n_clone} resampled with replacement under new user ids' if n_clone else ''})")
    else:
        shutil.copy(dev, req)
        print(f"requests: {dev}")
    fb = os.path.join(inp, "feedback.parquet")
    if a.feedback:
        shutil.copy(a.feedback, fb)
    else:
        sim.empty_feedback().write_parquet(fb)
    run_sub = os.path.join(cw, "sub")
    shutil.copytree(sub, run_sub)
    users = {_key(json.loads(x).get("user_id")) for x in open(req) if x.strip()} - {None}
    import polars as pl
    cat = os.path.join(data, "catalogue.parquet")
    items = pl.read_parquet(cat if os.path.exists(cat) else hist, columns=["item_id"])["item_id"].drop_nulls()
    item_keys = {_key(v) for v in items.unique().to_list()}
    num = [int(k) for k in item_keys if k.lstrip("-").isdigit()]
    n_items = max(num) + 1 if num else 0

    # 4) the timed, isolated dry run (the gate)
    pre = netns_prefix()
    iso = "env -i, other cwd, CPU only, " + (f"no network ({' '.join(pre)})" if pre else "NETWORK NOT ISOLATED")
    if not pre:
        warns.append("unshare not available: the dry run had network access (the organisers' VM may not)")
    score_row["isolation"] = "netns" if pre else "none"
    out = os.path.join(cw, "offers.csv")
    log = os.path.join(cw, "agent.log")
    el, st = run_isolated(run_sub, req, hist, fb, out, limit, a.cores, log, cw)
    got, bad = parse_offers_any(out, users, item_keys, n_items)
    cov = len(got) / max(len(users), 1)
    score_row.update(wall_s=f"{el:.2f}", coverage=f"{cov:.4f}")
    print(f"dry run ({iso}): status {st}  wall {el:.2f}s of limit {limit:g}s ({el / limit:.0%})  valid offers "
          f"{len(got)}/{len(users)}  invalid lines {bad}  distinct items {len({v[0] for v in got.values()})}  "
          f"log {log}")
    tail = open(log, errors="replace").read().strip().splitlines()[-4:] if os.path.exists(log) else []
    for ln in tail:
        print("   agent| " + ln[:200])

    # 5) import costs
    if not a.no_importtime and st == "ok":
        log2 = os.path.join(cw, "agent_importtime.log")
        run_isolated(run_sub, req, hist, fb, os.path.join(cw, "offers_importtime.csv"), limit, a.cores, log2, cw,
                     {"PYTHONPROFILEIMPORTTIME": "1"})
        tot, top = import_report(log2)
        print(f"imports: {tot:.2f}s in top-level imports; top: " + ", ".join(f"{n} {s:.2f}s" for s, n in top))

    shutil.rmtree(inp, ignore_errors=True)
    print(f"scratch: {cw}")

    # 6) gate
    viol_f = os.path.join(cw, "guard_violations.txt")
    viol = open(viol_f).read().splitlines() if os.path.exists(viol_f) else []
    if viol:
        for v in viol[:5]:
            print("   !! outside access:", v)
        return finish("FAIL", f"the agent accessed files outside its bundle and inputs ({len(viol)}x), first: "
                              f"{viol[0]} (no training data at inference; paths relative to agent.py)")
    if not got or not st.startswith("ok"):
        return finish("FAIL", f"status {st}, {len(got)} valid offers")
    share = model_share(log)
    score_row["model_share"] = "n/a" if share is None else f"{share:.3f}"
    if share is not None:
        print(f"model share: {share:.1%} of users got the model's offer (the rest the fallback)")
    why = []
    if share is not None and share < 0.9:
        why.append(f"model share {share:.1%} < 90% (the deadline cut the model stage: --fast, or a smaller k)")
    if el > 0.5 * limit:
        why.append(f"wall {el:.2f}s > 0.5 x limit ({0.5 * limit:g}s)")
    if cov < 1.0:
        why.append(f"coverage {cov:.1%}")
    if not pre:
        why.append("network not isolated")
    if why:
        return finish("WARN", "; ".join(why))
    return finish("PASS", f"wall {el:.2f}s <= 0.5 x limit {limit:g}s, coverage 100%, isolated"
                          + ("" if share is None else f", model share {share:.1%}"))


if __name__ == "__main__":
    sys.exit(main())
