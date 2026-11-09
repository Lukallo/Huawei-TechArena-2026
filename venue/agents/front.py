#!/usr/bin/env python3
"""Bundle entry point (agent.py) for every venue rung except r0lite: normalises odd inputs, then runs the rung's
real agent (inner_agent.py in this folder). Contract: phase2/market/ROUNDS.md.

  plain market-format inputs  -> the inner agent runs in this process on the original files (no copy, no cost)
  quirks with numeric ids     -> inputs normalised into a scratch folder next to --out (datanorm.py); the inner agent
                                 runs in this process on them and writes --out itself (same user / item ids)
  string ids                  -> a fallback in ORIGINAL ids is written to --out first; the inner agent runs as a
                                 subprocess on the normalised (int) inputs with the time left, and its last complete
                                 file is translated back to the original ids (anytime: a kill still leaves --out valid)
  unusable inputs             -> one line on stdout, the fallback (if any) stays, exit 3
front.json (written at build): colmap / eventmap (--map), all_positive_ok (r0), items (item_ids.json if the build
data used string item ids).
"""
import argparse
import json
import os
import runpy
import shutil
import subprocess
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
T0 = time.time()
INNER = os.path.join(_here, "inner_agent.py")


def run_inner_inprocess(argv):
    sys.argv = [INNER] + argv
    runpy.run_path(INNER, run_name="__main__")


def main():
    ap = argparse.ArgumentParser()
    for k in ("--requests", "--history", "--feedback", "--out"):
        ap.add_argument(k, default="")
    a, rest = ap.parse_known_args()
    argv = ["--requests", a.requests, "--history", a.history, "--feedback", a.feedback, "--out", a.out]
    cfg = {}
    if os.path.exists(os.path.join(_here, "front.json")):
        cfg = json.load(open(os.path.join(_here, "front.json")))
    import datanorm as dn
    colmap, eventmap = cfg.get("colmap") or {}, cfg.get("eventmap") or {}
    try:
        f = dn.inspect(a.history, a.requests, colmap)
    except Exception as e:  # unreadable history: the inner agent will say more; keep the original behaviour
        print(f"front: cannot inspect the history ({type(e).__name__}: {e}); running the agent as is", flush=True)
        f = {"user_id_kind": "int", "item_id_kind": "int", "clicked_source": "clicked"}
    item_ids = json.load(open(os.path.join(_here, cfg["items"]))) if cfg.get("items") else None
    if not dn.needs_norm(f) and not item_ids and not colmap:
        return run_inner_inprocess(argv)
    stringy = f.get("user_id_kind") == "str" or f.get("item_id_kind") == "str" or item_ids is not None \
        or f.get("req_user_kind") == "str"
    out_dir = os.path.dirname(os.path.abspath(a.out)) or "."
    work = os.path.join(out_dir, f".venue_norm_{os.getpid()}")
    if stringy:                                      # fallback in original ids, before anything else
        req = [json.loads(x) for x in open(a.requests) if x.strip()]
        top = None
        pj = os.path.join(_here, "pop.json")
        if os.path.exists(pj):
            t = json.load(open(pj)).get("top_orig") or []
            top = t[0] if t else None
        tmp = a.out + ".tmp"
        with open(tmp, "w") as fo:
            fo.write("user_id,item_id\n")
            for q in req:
                hi = [i for i in (q.get("history_item_ids") or []) if i is not None]
                it = hi[-1] if hi else top
                if q.get("user_id") is not None and it is not None:
                    fo.write(f"{q['user_id']},{it}\n")
        os.replace(tmp, a.out)
        print(f"front: fallback in original ids written {time.time() - T0:.2f}s", flush=True)
    try:
        paths, info, umap, imap = dn.normalize({"history": a.history, "requests": a.requests,
                                                "feedback": a.feedback}, work, item_ids, colmap, eventmap,
                                               all_positive_ok=bool(cfg.get("all_positive_ok")))
    except dn.DataError as e:
        print(f"front: REFUSED inputs: {e}", flush=True)
        shutil.rmtree(work, ignore_errors=True)
        sys.exit(3)
    print(f"front: normalised inputs ({info}) {time.time() - T0:.2f}s", flush=True)
    nargv = ["--requests", paths.get("requests", a.requests), "--history", paths["history"],
             "--feedback", paths.get("feedback", a.feedback), "--out", a.out]
    if not stringy:
        try:
            run_inner_inprocess(nargv)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return
    # string ids: inner agent in a subprocess writing int ids; translate its last complete file back
    out_int = os.path.join(work, "offers_int.csv")
    nargv[-1] = out_int
    limit = float(os.environ.get("TIME_LIMIT_S", cfg.get("limit_s", 60)))
    left = limit - (time.time() - T0) - max(1.0, 0.1 * limit)
    env = dict(os.environ, TIME_LIMIT_S=f"{max(left, 1.0):.2f}")
    if cfg.get("baked_mask_orig"):     # baked mask keyed by ORIGINAL user ids -> this run's int ids
        import numpy as np
        with np.load(os.path.join(_here, cfg["baked_mask_orig"]), allow_pickle=False) as z:
            us, its = z["user_id"].tolist(), z["item_id"].tolist()
        keep = [(umap.idx[str(u)], i) for u, i in zip(us, its) if str(u) in umap.idx]
        mp = os.path.join(work, "masked_int.npz")
        np.savez(mp, user_id=np.array([k for k, _ in keep], np.int64), item_id=np.array([i for _, i in keep], np.int64))
        env["VENUE_BAKED_MASK"] = mp
        print(f"front: baked mask {len(keep)} of {len(us)} pairs for users in this run", flush=True)
    p = subprocess.Popen([sys.executable, INNER] + nargv, cwd=_here, env=env)
    try:
        p.wait(timeout=max(left, 0.5))
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        print("front: inner agent stopped at the deadline; translating its last complete file", flush=True)
    uback = {k: v for k, v in enumerate(umap.ids)} if umap.ids else None
    iback = {k: v for k, v in enumerate(imap.ids)} if imap is not None else None
    n = 0
    if os.path.exists(out_int):
        text = open(out_int).read()
        text = text[: text.rfind("\n") + 1]
        tmp = a.out + ".tmp"
        with open(tmp, "w") as fo:
            fo.write("user_id,item_id\n")
            for line in text.splitlines()[1:]:
                parts = line.split(",")
                try:
                    u, i = int(parts[0]), int(parts[1])
                except (ValueError, IndexError):
                    continue
                uo = uback.get(u, u) if uback else u
                io = iback.get(i, i) if iback else i
                fo.write(f"{uo},{io}\n")
                n += 1
        if n:
            os.replace(tmp, a.out)
    shutil.rmtree(work, ignore_errors=True)
    print(f"front: {n} offers translated back to the original ids; done {time.time() - T0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
