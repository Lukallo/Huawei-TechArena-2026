#!/usr/bin/env python3
"""Build one self-contained submission folder for a rung (called by venue/run.sh; deterministic, no network).

  python venue/build.py RUNG DATA_DIR OUT_DIR [--limit S] [--fast] [--from SUB] [--feedback P] [--requests P ...]

DATA_DIR holds history.parquet (market format: event_id, user_id, item_id, timestamp, clicked), optionally
catalogue.parquet and dev_requests.jsonl; a market folder (with public/) also works.
Rungs (toolkit/SCENARIOS.md §1):
  r0         popularity (recent window)                        runtime: polars only, < 1 s
  r1         compete: offerlib co-click/CTR model + MNL rival-aware policy (--fast: baseline = last click / popular)
  r2         lane A GBDT offer scorer, trained HERE, shipped in native formats (LightGBM .txt, npz arrays, json);
             argmax policy, value-ordered anytime (--fast: k=20, 300 rounds)
  r3, r4     NOT BUILT YET: build r2 and say so
  mask       DEFAULT: r2 model; lane A best after masking items this user rejected or skipped from us (released
             feedback read at run time; port of market-v3 laneA_mask). --value-col COL: maximise value x p
  mnlclone   r2 model; keep the best unless a likely clone makes the uncontested 2nd/3rd worth more (switch rule)
  policy     r2 model + competition-aware choice (MNL expected credit against heuristic rival offers)
  learn      phase2/market/agents/learner (IPS bandit over offer rules; uses released feedback at run time)
  calibrate  r2 model + Platt/isotonic map fitted on released responses (--feedback, --requests) + MNL policy
--from SUB reuses SUB's native model files (from an r2/policy/calibrate build) instead of training.
The folder is built as OUT.partial and renamed at the end; an existing OUT is kept as OUT.prev.
Training checkpoint: $VENUE_WORK/ckpt/model_<history md5>-<md5 of data + training code>-fast<0|1>.pkl, so a re-run after an SSH drop or a crash
(and policy / calibrate on the same data) skips the finished training.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, os.path.join(REPO, "phase2", "offer"), os.path.join(REPO, "phase2", "market", "agents"),
                os.path.join(HERE, "agents")]
RUNGS = ["r0", "r1", "r2", "r3", "r4", "mask", "mnlclone", "policy", "learn", "calibrate"]
WORK = os.environ.get("VENUE_WORK", os.path.expanduser("~/venue_work"))
T0 = time.time()


def log(msg):
    print(f"[build {time.time() - T0:6.1f}s] {msg}", flush=True)


def md5(path, cap=200 << 20):
    if os.path.getsize(path) > cap:
        st = os.stat(path)
        return f"size{st.st_size}-mtime{int(st.st_mtime)}"
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def data_paths(d):
    for c in (d, os.path.join(d, "public")):
        if os.path.isfile(os.path.join(c, "history.parquet")):
            return os.path.abspath(c)
    raise SystemExit(f"no history.parquet in {d} or {d}/public (convert the venue data to the market format first)")


def git_commit():
    """Short commit: VERSION (written into the tarball by make_tarball.sh; the VM has no .git), else git."""
    vf = os.path.join(REPO, "VERSION")
    if os.path.exists(vf):
        return open(vf).read().split()[0]
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def load_data(d):
    import polars as pl
    hist = pl.read_parquet(os.path.join(d, "history.parquet"))
    req = []
    dev = os.path.join(d, "dev_requests.jsonl")
    if os.path.exists(dev):
        req = [json.loads(x) for x in open(dev) if x.strip()]
    cat = os.path.join(d, "catalogue.parquet")
    n_items = int(hist["item_id"].max()) + 1
    if os.path.exists(cat):
        # the catalogue defines what may be offered: request items outside it stay unknown to the model
        n_items = max(n_items, int(pl.read_parquet(cat)["item_id"].max()) + 1)
    else:
        for q in req:
            if q["history_item_ids"]:
                n_items = max(n_items, max(q["history_item_ids"]) + 1)
    return hist, req, n_items


def copy(src, dst_dir, name=None):
    os.makedirs(dst_dir, exist_ok=True)
    shutil.copy2(src, os.path.join(dst_dir, name or os.path.basename(src)))


def train_or_reuse(a, d, timings):
    """The OfferModel: --from SUB (native files), else a checkpoint with the same data + code, else train now.
    (The checkpoint is a pickle in $VENUE_WORK/ckpt only; it never goes into a bundle.)"""
    import offer
    import venue_offer as vo
    if a.from_sub:
        if not os.path.exists(os.path.join(a.from_sub, "model_meta.json")):
            raise SystemExit(f"--from {a.from_sub}: no native model there (model_meta.json)")
        log(f"reusing model from {a.from_sub}")
        return vo.load_native(a.from_sub)
    # key = data (every input load_data reads) + the training code + settings, so a code fix invalidates the cache
    data_files = [os.path.join(d, f) for f in ("history.parquet", "dev_requests.jsonl", "catalogue.parquet")]
    code_files = [os.path.join(REPO, "phase2", "offer", "offer.py"), os.path.join(REPO, "toolkit", "gbdt.py"),
                  os.path.join(HERE, "build.py")] + sorted(glob.glob(os.path.join(HERE, "agents", "*.py")))
    h = hashlib.md5()
    for f in data_files + code_files:
        h.update(f"{os.path.basename(f)}={md5(f) if os.path.exists(f) else '-'};".encode())
    h.update(f"VENUE_TRAIN_DAYS={os.environ.get('VENUE_TRAIN_DAYS', '').strip()};".encode())   # build-time setting
    if os.environ.get("VENUE_SHORT_FIXED", "").strip() not in ("", "0"):                         # only when on: the
        h.update(f"VENUE_SHORT_FIXED={os.environ['VENUE_SHORT_FIXED'].strip()};".encode())     # default key is unchanged
    if os.environ.get("VENUE_GBDT_OBJECTIVE", "").strip() not in ("", "binary"):              # Q6: same, only when on
        h.update(f"VENUE_GBDT_OBJECTIVE={os.environ['VENUE_GBDT_OBJECTIVE'].strip()};".encode())
    fp = f"{md5(os.path.join(d, 'history.parquet'))[:12]}-{h.hexdigest()[:12]}-fast{int(a.fast)}"
    ck = os.path.join(WORK, "ckpt")
    os.makedirs(ck, exist_ok=True)
    pk = os.path.join(ck, f"model_{fp}.pkl")
    if os.path.exists(pk):
        try:
            m = offer.OfferModel.load(pk)
            log(f"checkpoint hit (same data, same settings): {pk} (delete it to retrain)")
            timings["train_s"] = 0.0
            return m
        except Exception as e:  # truncated / corrupt: never let it block every later build
            log(f"checkpoint unreadable ({type(e).__name__}: {str(e)[:80]}), deleting it and retraining")
            try:
                os.remove(pk)
            except OSError:
                pass
    import venue_offer as vo
    t = time.time()
    hist, req, n_items = load_data(d)
    timings["load_s"] = round(time.time() - t, 2)
    log(f"data: {hist.height:,} rows, {n_items} items; training lane A OfferModel (N_THREADS={os.environ.get('N_THREADS')})")
    t = time.time()
    m = vo.fit_model(hist, req, n_items, max_rounds=300 if a.fast else 3000)
    timings["train_s"] = round(time.time() - t, 2)
    tmp = f"{pk}.{os.getpid()}.tmp"           # unique per process; atomic replace (concurrent builds are safe)
    m.save(tmp)
    os.replace(tmp, pk)
    log(f"trained in {timings['train_s']}s; checkpoint {pk}")
    return m


FB_EXT = (".parquet", ".pq", ".csv", ".tsv", ".txt")


def read_table(f):
    import polars as pl
    ext = os.path.splitext(f)[1].lower()
    if ext in (".parquet", ".pq"):
        return pl.read_parquet(f)
    with open(f, errors="replace") as fh:
        head = fh.read(4096)
    sep = "\t" if ext == ".tsv" or head.count("\t") > head.count(",") else ","
    return pl.read_csv(f, separator=sep, infer_schema_length=100_000)


def read_feedback(paths):
    """Released feedback: parquet / csv / tsv files, globs or folders (repeated and/or comma-separated)."""
    import polars as pl
    files = []
    for p in [x for q in paths for x in q.split(",") if x]:
        if os.path.isdir(p):
            files += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(FB_EXT))
        else:
            files += sorted(glob.glob(p))
    if not files:
        raise SystemExit(f"no feedback file (.parquet/.csv/.tsv) found in {paths}")
    try:
        fb = pl.concat([read_table(f) for f in files], how="diagonal_relaxed")
    except Exception as e:
        raise SystemExit(f"cannot read the feedback files {files}: {type(e).__name__}: {e}")
    return fb, files


def read_requests(paths):
    out, files = {}, []
    for p in paths:
        fs = sorted(glob.glob(os.path.join(p, "**", "requests.jsonl"), recursive=True)) if os.path.isdir(p) \
            else sorted(glob.glob(p))
        for f in fs:
            files.append(f)
            for x in open(f):
                if x.strip():
                    q = json.loads(x)
                    out[q["request_id"]] = q
    return out, files


def fit_calibration(a, m, sub, timings):
    import numpy as np
    import polars as pl

    import offer
    import venue_offer as vo
    if not a.feedback or not a.requests:
        raise SystemExit("calibrate needs --feedback (released responses: a parquet file, glob or folder, e.g. "
                         "mk/released/us) and --requests (the requests.jsonl of those rounds, or the market folder)")
    t = time.time()
    fb, ffiles = read_feedback(a.feedback)
    rq, rfiles = read_requests(a.requests)
    if "agent" in fb.columns:
        fb = fb.filter(pl.col("agent") == "self")
    fb = fb.filter(pl.col("item_id") >= 0)
    keep = [r in rq for r in fb["request_id"].to_list()]
    n_miss = len(keep) - sum(keep)
    fb = fb.filter(pl.Series(keep))
    log(f"calibration rows {fb.height} (feedback files {len(ffiles)}, requests files {len(rfiles)}, "
        f"{n_miss} rows without a matching request dropped)")
    hs = vo.histories([rq[r] for r in fb["request_id"].to_list()])
    items = fb["item_id"].to_numpy().astype(np.int64)[:, None]
    p = m.score(hs, items)[:, 0]
    y = fb["response"].to_numpy().astype(float)
    ok = np.isfinite(p)
    c, diag = vo.calib_fit(p[ok], y[ok])
    diag["rows_unknown_item"] = int((~ok).sum())
    json.dump(c, open(os.path.join(sub, "calib.json"), "w"))
    timings["calib_s"] = round(time.time() - t, 2)
    log("calibration: " + json.dumps(diag))
    return diag


GBDT_RUNGS = {"r2": "argmax", "mask": "mask", "mnlclone": "mnlclone", "policy": "mnl", "calibrate": "mnl"}


def bake_rejections(rej):
    """{user: set(items)} -> (users, items) int64 pair arrays for masked.npz."""
    import numpy as np
    pairs = sorted((u, i) for u, s in rej.items() for i in s)
    u = np.array([x[0] for x in pairs], np.int64)
    i = np.array([x[1] for x in pairs], np.int64)
    return u, i


def wrap_front(part, inner_src, front_cfg=None):
    """Every bundle's agent.py is the front (agents/front.py: normalises odd inputs, maps string ids and back); the
    rung's own agent becomes inner_agent.py."""
    copy(inner_src, part, "inner_agent.py")
    copy(os.path.join(HERE, "agents", "front.py"), part, "agent.py")
    copy(os.path.join(HERE, "agents", "datanorm.py"), part)
    copy(os.path.join(HERE, "agents", "venue_policy.py"), part)
    json.dump(front_cfg or {}, open(os.path.join(part, "front.json"), "w"), indent=1)


def assemble_gbdt(part, m, pop, cfg, value=None, rej=None, front_cfg=None):
    """Write a GBDT-agent bundle into `part`: native model files, the agent and its copied modules, config.json.
    rej {user: set(items)}: rejections baked into masked.npz (applied at inference without any runtime input)."""
    import venue_offer as vo
    agents = os.path.join(REPO, "phase2", "market", "agents")
    vo.export_native(m, part)
    if rej is not None:
        import numpy as np
        u, i = bake_rejections(rej)
        np.savez(os.path.join(part, "masked.npz"), user_id=u, item_id=i)
        cfg["baked_mask"] = "masked.npz"
    json.dump(pop, open(os.path.join(part, "pop.json"), "w"))
    if value is not None:
        import numpy as np
        np.save(os.path.join(part, "item_value.npy"), np.asarray(value, np.float32))
    wrap_front(part, os.path.join(HERE, "agents", "gbdt_agent.py"), front_cfg)
    copy(os.path.join(HERE, "agents", "venue_offer.py"), part)
    copy(os.path.join(HERE, "agents", "venue_policy.py"), part)
    copy(os.path.join(REPO, "phase2", "offer", "offer.py"), part)
    copy(os.path.join(agents, "offerlib.py"), part)
    for f in ("__init__.py", "gbdt.py", "anytime.py"):
        copy(os.path.join(REPO, "toolkit", f), os.path.join(part, "toolkit"))
    json.dump(cfg, open(os.path.join(part, "config.json"), "w"), indent=1)


def load_values(d, col, n_items):
    """Per-item values for value x p: column `col` of DATA/catalogue.parquet (item_id + col), else of the history
    (first value per item). Items without a value get the median. Returns (array of n_items, info dict)."""
    import numpy as np
    import polars as pl
    src = None
    for f in ("catalogue.parquet", "history.parquet"):
        p = os.path.join(d, f)
        if os.path.exists(p) and col in pl.read_parquet_schema(p):
            src = p
            break
    if src is None:
        raise SystemExit(f"--value-col {col}: no such column in {d}/catalogue.parquet or history.parquet")
    t = pl.read_parquet(src, columns=["item_id", col]).group_by("item_id").agg(pl.col(col).first()).drop_nulls()
    ids, vals = t["item_id"].to_numpy(), t[col].to_numpy().astype(float)
    ok = (ids >= 0) & (ids < n_items) & np.isfinite(vals)
    v = np.full(n_items, float(np.median(vals[ok])) if ok.any() else 1.0)
    v[ids[ok]] = vals[ok]
    return v, {"source": os.path.basename(src), "column": col, "items_with_value": int(ok.sum()),
               "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def unreserve(out):
    """Remove the hidden marker .NAME.reserved that run.sh --round made for this bundle name (if any)."""
    try:
        os.rmdir(os.path.join(os.path.dirname(out), "." + os.path.basename(out) + ".reserved"))
    except OSError:
        pass


def build(a):
    rung = a.rung
    d = data_paths(a.data)
    d_raw = d
    out = os.path.abspath(a.out.rstrip("/"))
    real_out, real_d = os.path.realpath(out), os.path.realpath(d)
    for p in (real_d, os.path.realpath(a.data)):
        if p == real_out or p.startswith(real_out + os.sep):
            raise SystemExit(f"refusing: OUT_DIR {out} equals or contains the data dir {p} "
                             f"(the old OUT is moved to OUT.prev, which would move the data). Pick another OUT_DIR.")
    part = out + ".partial"
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part)
    timings, extra = {}, {}
    built = rung
    if rung in ("r3", "r4"):
        print("=" * 78)
        print(f"!! {rung.upper()} IS NOT READY (SASRec feature / MNL blend not wired into a submission yet).")
        print(f"!! Building r2 instead. BUILD.json records requested={rung}, built=r2.")
        print("=" * 78, flush=True)
        built = "r2"
    agents = os.path.join(REPO, "phase2", "market", "agents")
    import polars as pl
    import datanorm as dn
    import venue_policy as vp
    # odd data (null / float / string ids, no clicked, no event_id, Datetime or ms timestamps): normalise a copy
    try:
        cmap0, emap0 = vp.parse_map(a.map)
    except vp.FeedbackError as e:
        raise SystemExit(f"!! {e}")
    dev = os.path.join(d, "dev_requests.jsonl")
    finds = dn.inspect(os.path.join(d, "history.parquet"), dev, cmap0)
    for ln in dn.warn_lines(finds):
        print(ln, flush=True)
    imap, ukind = None, "int"
    if dn.needs_norm(finds) or cmap0:
        key = hashlib.md5(f"{md5(os.path.join(d, 'history.parquet'))}|{a.map}|{built == 'r0'}".encode()).hexdigest()
        nd = os.path.join(WORK, "norm", key[:16])
        try:
            paths, ninfo, umap, imap = dn.normalize(
                {"history": os.path.join(d, "history.parquet"), "requests": dev,
                 "catalogue": os.path.join(d, "catalogue.parquet")}, nd, None, cmap0, emap0,
                all_positive_ok=built == "r0")
        except dn.DataError as e:
            raise SystemExit(f"!! data refused: {e}")
        if "requests" in paths:
            os.replace(paths["requests"], os.path.join(nd, "dev_requests.jsonl"))
        ukind = ninfo.get("user_kind", "int")
        log(f"normalised the data into {nd}: {ninfo}")
        extra["normalized"] = ninfo
        d = nd
    front_cfg = {"colmap": cmap0, "eventmap": emap0, "all_positive_ok": built == "r0", "limit_s": a.limit}
    if imap is not None:
        json.dump(imap.ids, open(os.path.join(part, "item_ids.json"), "w"))
        front_cfg["items"] = "item_ids.json"
    h = pl.read_parquet(os.path.join(d, "history.parquet"), columns=["item_id", "timestamp", "clicked"])
    h = h.filter((pl.col("clicked") == 1) & pl.col("item_id").is_not_null())
    w = 2.0
    h = h.filter(pl.col("timestamp") >= h["timestamp"].max() - int(w * 86400))
    top = h["item_id"].value_counts(sort=True)["item_id"].head(100).to_list()
    pop = {"top": top, "window_days": w,          # every pop.json-reading agent's earliest fallback answer
           "top_orig": [imap.ids[i] for i in top] if imap is not None else top}
    if built == "r0":
        json.dump(pop, open(os.path.join(part, "pop.json"), "w"))
        wrap_front(part, os.path.join(HERE, "agents", "pop_agent.py"), front_cfg)
        extra["top_item"] = top[0]
    elif built == "r1":
        variant = "baseline" if a.fast else "compete"
        wrap_front(part, os.path.join(agents, variant, "agent.py"), front_cfg)
        copy(os.path.join(agents, "offerlib.py"), part)
        json.dump(pop, open(os.path.join(part, "pop.json"), "w"))
        extra["variant"] = variant
    elif built == "learn":
        wrap_front(part, os.path.join(agents, "learner", "agent.py"), front_cfg)
        copy(os.path.join(agents, "offerlib.py"), part)
        json.dump(pop, open(os.path.join(part, "pop.json"), "w"))
    elif built in GBDT_RUNGS:
        m = train_or_reuse(a, d, timings)
        cfg = {"k": 20 if a.fast else 50, "policy": GBDT_RUNGS[built], "lam": 0.5, "calib": None, "value": None,
               "chunk": 2000, "limit_s": a.limit, "margin": 0.15}
        value = None
        if a.value_col:
            if built not in ("mask", "r2"):
                raise SystemExit(f"--value-col works with the mask and r2 rungs, not {built}")
            value, vinfo = load_values(d, a.value_col, m.n_items)
            cfg["value"] = "item_value.npy"
            extra["value"] = vinfo
            log(f"value-weighted (value x p) from column {a.value_col!r}: {vinfo}")
        if built == "calibrate":
            extra["calibration"] = fit_calibration(a, m, part, timings)
            cfg["calib"] = "calib.json"
        rej = None
        if built == "mask":
            # the venue runs submissions on new data in an isolated VM: our feedback may NOT be passed at inference,
            # so the rejected / skipped pairs are BAKED into the bundle now (masked.npz); a runtime file is a bonus
            import venue_policy as vp
            rej = {}
            if a.feedback:
                fb, ffiles = read_feedback(a.feedback)
                try:
                    cmap, emap = vp.parse_map(a.map)
                    rej, info = vp.own_rejections(fb, a.self_label, a.own_only, cmap, emap)
                except vp.FeedbackError as e:
                    raise SystemExit(f"!! mask --feedback refused: {e}")
                extra["baked_feedback_files"] = ffiles
                extra["baked_feedback_info"] = info
                lab = "--own-only: every row is ours" if a.own_only else f"label {a.self_label}"
                print(f"mask: baked {info['pairs']} pairs for {info['users']} users from {info['own_rows']} of our "
                      f"rows ({lab}); {info['rows']} rows in {len(ffiles)} file(s)"
                      + (f"; labels {info['labels']}" if "labels" in info else ""), flush=True)
                cfg["self_label"], cfg["own_only"] = a.self_label, a.own_only   # runtime feedback: same rules
            if rej and (imap is not None or ukind != "int"):
                # string ids: items through the build-time item map; string users stay ORIGINAL ids (masked_orig.npz),
                # the front maps them to each run's ints
                import numpy as np
                pairs, miss = [], 0
                for u, s in rej.items():
                    for i in s:
                        ii = imap.idx.get(str(i)) if imap is not None else int(i)
                        if ii is None:
                            miss += 1
                            continue
                        pairs.append((u if ukind == "str" else int(u), ii))
                if miss:
                    print(f"mask: {miss} rejected items are not in the build data's item map (skipped)")
                if ukind == "str":
                    np.savez(os.path.join(part, "masked_orig.npz"), user_id=np.array([str(u) for u, _ in pairs]),
                             item_id=np.array([i for _, i in pairs], np.int64))
                    front_cfg["baked_mask_orig"] = "masked_orig.npz"
                    rej = None
                else:
                    rej = {}
                    for u, i in pairs:
                        rej.setdefault(u, set()).add(i)
                n_pairs = len(pairs)
                extra["baked_mask"] = {"users": len({u for u, _ in pairs}), "pairs": n_pairs}
            else:
                n_pairs = sum(len(s) for s in rej.values())
                extra["baked_mask"] = {"users": len(rej), "pairs": n_pairs}
            if n_pairs:
                log(f"mask: baked {n_pairs} rejected/skipped (user, item) pairs for {extra['baked_mask']['users']} "
                    f"users from {len(extra['baked_feedback_files'])} feedback file(s) into the bundle")
            else:
                print("=" * 78 + "\n!! WARN: mask == r2 (no feedback baked in): "
                      + ("the feedback holds no rejected/skipped offers of ours." if a.feedback else
                         "pass --feedback PATH[,PATH...] with our released responses (round 2+).")
                      + "\n!! At the venue the agent may NOT see any feedback at run time.\n" + "=" * 78, flush=True)
        assemble_gbdt(part, m, pop, cfg, value, rej, front_cfg)
        extra["config"] = cfg
    else:
        raise SystemExit(f"unknown rung {rung}; have {RUNGS}")
    files = {}
    for root, _, fs in os.walk(part):
        for f in fs:
            p = os.path.join(root, f)
            files[os.path.relpath(p, part)] = md5(p)
    timings["build_total_s"] = round(time.time() - T0, 2)
    meta = {"requested_rung": rung, "built_rung": built, "stub": rung != built, "data_dir": d_raw,
            "data_dir_used": d, "history_md5": md5(os.path.join(d_raw, "history.parquet")), "limit_s": a.limit, "fast": a.fast,
            "from": a.from_sub, "git": git_commit(), "built_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "timings": timings, "files_md5": files, **extra}
    json.dump(meta, open(os.path.join(part, "BUILD.json"), "w"), indent=1, default=str)
    if os.path.isdir(out) and not os.listdir(out):
        os.rmdir(out)                            # an empty folder (older run.sh reserved the name itself)
    if os.path.exists(out):
        shutil.rmtree(out + ".prev", ignore_errors=True)
        os.replace(out, out + ".prev")
    os.replace(part, out)                        # atomic: OUT appears complete (BUILD.json was written last)
    unreserve(out)
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs)
    log(f"submission {out}: rung {built}{' (requested ' + rung + ')' if rung != built else ''}, "
        f"{len(files)} files, {size / 1e6:.1f} MB, timings {timings}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rung", choices=RUNGS)
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--limit", type=float, default=60.0)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--from", dest="from_sub", default=None)
    ap.add_argument("--feedback", action="append", default=[])
    ap.add_argument("--requests", action="append", default=[])
    ap.add_argument("--value-col", default=None, help="mask / r2: maximise value x p with this item column")
    ap.add_argument("--self", dest="self_label", default="self",
                    help="mask --feedback: OUR label in the feedback's agent column (default 'self', as in the sim)")
    ap.add_argument("--own-only", action="store_true",
                    help="mask --feedback: the file has no agent column and holds ONLY our rows")
    ap.add_argument("--map", default="", help="mask --feedback: column renames SRC=CANON and event:WORD=accept|reject")
    a = ap.parse_args()
    out = os.path.abspath(a.out.rstrip("/"))
    # one writer per OUT: an exclusive non-blocking lock (outside the parent folder, so it never looks like a bundle)
    import fcntl
    ld = os.path.join(WORK, "locks")
    os.makedirs(ld, exist_ok=True)
    lockf = os.path.join(ld, hashlib.md5(out.encode()).hexdigest()[:16] + ".lock")
    fd = open(lockf, "w")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"refusing: another build is writing {out} right now (lock {lockf}). Wait for it to finish "
                         f"or pick another OUT_DIR; nothing was changed.")
    fd.write(f"{os.getpid()} {out}\n")
    fd.flush()
    try:
        build(a)
    finally:                                     # a failed build never leaves OUT.partial behind
        shutil.rmtree(out + ".partial", ignore_errors=True)
        unreserve(out)
        fcntl.flock(fd, fcntl.LOCK_UN)
        fd.close()


if __name__ == "__main__":
    main()
