"""HTTPS-only Vast driver for the GPU smoke test (no SSH needed): for sessions that can reach console.vast.ai over HTTPS
but cannot open SSH (e.g. zero's cloud session, where the proxy injects the API key).

    python toolkit/gpu_smoke/vast_api.py --dry-run      # key check, credit, best offer, cost; creates nothing
    python toolkit/gpu_smoke/vast_api.py                # the paid run

How it works: the code (toolkit/gbdt.py, toolkit/slatenet.py, phase2/sasrec, make_synth.py, toolkit/gpu_smoke) goes in as a
base64 tarball in the instance's environment; the container command unpacks it and runs run_all.sh (SETUP=1); results
come back through Vast's log API (stdout). Money guards: price ceiling, verified destroy on exit/signal, a detached killer
process here at HARD_S, and a self-destruct inside the instance (its own CONTAINER_API_KEY) at HARD_S + 10 min.
Endpoints mirror vastai 1.11.0 (api/offers.py, api/instances.py). The API key is never read or printed here: the proxy
injects it (Authorization header); set VAST_AUTH to a real "Bearer <key>" only outside such a proxy.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import time

import urllib.request
import urllib.error

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.environ.get("VAST_URL", "https://console.vast.ai")
API = BASE + "/api/v0"
AUTH = os.environ.get("VAST_AUTH", "Bearer proxy-injected")
IMAGE = "nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04"
ENV_CHUNK = 28000          # Vast rejects env > 32KB total; the rest of the payload goes inline in the command
FILES = ["toolkit/__init__.py", "toolkit/gbdt.py", "toolkit/slatenet.py", "toolkit/test_slatenet.py",
         "phase2/sasrec/sasrec.py", "phase2/sasrec/test_sasrec.py", "make_synth.py",
         "toolkit/gpu_smoke/bench.py", "toolkit/gpu_smoke/run_all.sh", "toolkit/gpu_smoke/requirements.txt"]

BOOT = r"""set -u
export DEBIAN_FRONTEND=noninteractive
echo "GS boot $(date -u +%T)"
apt-get update -qq >/dev/null && apt-get install -y -qq curl ca-certificates >/dev/null || echo "GS WARN curl install failed"
# self-destruct with the instance's own key, independent of the controller
( sleep $GS_HARD_S; curl -s -X DELETE -H "Authorization: Bearer ${CONTAINER_API_KEY:-none}" \
    "https://console.vast.ai/api/v0/instances/${CONTAINER_ID:-0}/" ; echo "GS self-destruct sent" ) &
mkdir -p /root/w && cd /root/w && printf '%s%s' "$GS_PAYLOAD" "__GS_P2__" | base64 -d | tar xz && echo "GS payload unpacked"
SETUP=1 MAX_S=$GS_RUN_S OUT=/root/w/out bash toolkit/gpu_smoke/run_all.sh
echo "GSRESULTS_BEGIN"; cat /root/w/out/results.jsonl 2>/dev/null | sed 's/^/GSR /'; echo "GSRESULTS_END"
echo "GSDONE $(date -u +%T)"
sleep 7200
"""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def call(method, path, body=None, timeout=60, raw_url=None):
    url = raw_url or (BASE + path if path.startswith("/api/v1/") else API + path)
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)
    if raw_url is None:
        req.add_header("Authorization", AUTH)
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", "gpu-smoke/1.0")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode()
            code = r.status
    except urllib.error.HTTPError as e:
        txt, code = e.read().decode(errors="replace"), e.code
    try:
        return code, json.loads(txt)
    except ValueError:
        return code, txt


def payload_b64():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for f in FILES:
            t.add(os.path.join(ROOT, f), arcname=f)
    return base64.b64encode(buf.getvalue()).decode()


def search(max_dph):
    # verified single H100 (any form factor), driver >= CUDA 13.0 (the venue runs 13.0). Prefer an exact 13.0 driver
    # (it also tests torch's cu132 build on a 13.0 driver, as at the venue), then price.
    offers = []
    for g in ("H100 SXM", "H100 PCIE", "H100 NVL"):
        q = {"verified": {"eq": True}, "rentable": {"eq": True}, "external": {"eq": False},
             "gpu_name": {"eq": g}, "num_gpus": {"eq": 1}, "reliability2": {"gt": 0.98},
             "cuda_max_good": {"gte": 13.0}, "disk_space": {"gte": 80}, "inet_down": {"gte": 300},
             "cpu_cores_effective": {"gte": 16}, "order": [["dph_total", "asc"]], "type": "on-demand", "limit": 10}
        code, d = call("POST", "/bundles/", q)
        if code != 200 or not isinstance(d, dict):
            raise SystemExit(f"ABORT: search failed HTTP {code}: {str(d)[:300]}")
        offers += [o for o in d.get("offers", []) if o.get("dph_total", 99) <= max_dph]
    offers.sort(key=lambda o: (round(float(o.get("cuda_max_good") or 0), 1) != 13.0, o["dph_total"]))
    return offers


def show(iid):
    code, d = call("GET", f"/instances/{iid}/?owner=me")
    if code == 200 and isinstance(d, dict):
        return d.get("instances")      # None once destroyed
    return {"_error": code}


def destroy(iid):
    for i in range(10):
        code, d = call("DELETE", f"/instances/{iid}/", {})
        time.sleep(5)
        s = show(iid)
        if s is None:
            log(f"DESTROYED {iid}")
            return True
        log(f"destroy attempt {i + 1}: HTTP {code} {str(d)[:120]}; still present ({str(s)[:80]})")
    log(f"!!!!! WARNING: instance {iid} may STILL BE RUNNING: destroy it at https://cloud.vast.ai/instances/ !!!!!")
    return False


def get_logs(iid, tail=400):
    code, d = call("PUT", f"/instances/request_logs/{iid}/", {"tail": str(tail)})
    if code != 200 or not isinstance(d, dict):
        return None
    url = d.get("result_url")
    if not url:
        return str(d)
    for _ in range(40):
        time.sleep(1)
        c, txt = call("GET", None, raw_url=url, timeout=30)
        if c == 200:
            return txt if isinstance(txt, str) else json.dumps(txt)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-dph", type=float, default=4.00)
    ap.add_argument("--run-s", type=int, default=7200)
    ap.add_argument("--hard-s", type=int, default=8400)
    ap.add_argument("--poll-s", type=int, default=60)
    ap.add_argument("--out", default=os.path.join(ROOT, "gpu_smoke_vast_" + time.strftime("%Y%m%d_%H%M%S")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    code, u = call("GET", "/users/current/")
    if code != 200 or not isinstance(u, dict) or not u.get("id"):
        raise SystemExit(f"ABORT: API key rejected (HTTP {code})")
    log(f"key ok; credit ${u.get('credit', 0):.2f}")
    offers = search(a.max_dph)
    if not offers:
        raise SystemExit(f"ABORT: no H100 offer <= ${a.max_dph}/h matching the filters")
    o = offers[0]
    dph = float(o["dph_total"])
    log(f"best offer id={o['id']} {o.get('gpu_name')} ${dph:.3f}/h cuda_max={o.get('cuda_max_good')} rel={o.get('reliability2', 0):.4f} "
        f"cores={o.get('cpu_cores_effective')} host={o.get('host_id')} ({len(offers)} offers <= ceiling)")
    log(f"expected ~${dph * (a.run_s + 900) / 3600:.2f}; worst case ${dph * (a.hard_s + 600) / 3600:.2f}")
    pl = payload_b64()
    log(f"payload {len(pl):,} base64 chars ({len(FILES)} files)")
    if dph * (a.hard_s + 600) / 3600 > float(u.get("credit", 0)) + 0.01:
        raise SystemExit("ABORT: worst case exceeds the account credit")
    if a.dry_run:
        log("DRY RUN: nothing created.")
        return

    label = "gpu-smoke-" + time.strftime("%Y%m%d-%H%M%S")
    state = {"iid": None, "t0": time.time()}

    def find_by_label():   # v1 listing (v0 /instances/ returns 410 Gone)
        import urllib.parse
        qs = urllib.parse.urlencode({"select_filters": json.dumps({}),
                                     "order_by": json.dumps([{"col": "id", "dir": "asc"}]), "limit": 25})
        c, d = call("GET", "/api/v1/instances/?" + qs)
        rows = d.get("instances", []) if isinstance(d, dict) else []
        return [r["id"] for r in rows or [] if r.get("label") == label]

    def cleanup(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        ids = [state["iid"]] if state["iid"] else find_by_label()
        for i in ids:
            destroy(i)
        el = time.time() - state["t0"]
        log(f"elapsed {el:.0f}s, est. cost ${dph * el / 3600:.2f}")
        os._exit(0)

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, cleanup)
    try:
        body = {"client_id": "me", "image": IMAGE, "disk": 80, "label": label, "cancel_unavail": True,
                "runtype": "args", "args": ["bash", "-c", BOOT.replace("__GS_P2__", pl[ENV_CHUNK:])],
                "env": {"GS_PAYLOAD": pl[:ENV_CHUNK], "GS_RUN_S": str(a.run_s), "GS_HARD_S": str(a.hard_s + 600)}}
        code, d = call("PUT", f"/asks/{o['id']}/", body)
        iid = d.get("new_contract") if isinstance(d, dict) and d.get("success") else None
        if not iid:
            time.sleep(5)
            found = find_by_label()
            iid = found[0] if found else None
        if not iid:
            log(f"ABORT: create failed HTTP {code}: {str(d)[:400]}")
            return
        state["iid"] = iid
        open(os.path.join(a.out, "instance_id"), "w").write(str(iid))
        log(f"created instance {iid} ({label})")
        # detached killer in THIS container (survives this process; not a container restart)
        subprocess.Popen([sys.executable, __file__, "--kill-after", str(a.hard_s), "--iid", str(iid)],
                         start_new_session=True, stdout=open(os.path.join(a.out, "killer.log"), "w"),
                         stderr=subprocess.STDOUT)
        last_n, done = -1, False
        while time.time() - state["t0"] < a.run_s + 1500:
            time.sleep(a.poll_s)
            s = show(iid)
            st = s.get("actual_status") if isinstance(s, dict) else s
            txt = get_logs(iid, tail=2000) or ""
            open(os.path.join(a.out, "instance.log"), "w").write(txt)
            steps = re.findall(r"^== (\S+): (\w+)", txt, re.M)
            if len(steps) != last_n:
                log(f"+{time.time() - state['t0']:.0f}s status={st} steps={len(steps)} last={steps[-1] if steps else '-'}")
                last_n = len(steps)
            if "GS boot" not in txt and time.time() - state["t0"] > 900:
                log("ABORT: no sign of life in the instance logs after 15 min (logs API or container start failed)")
                break
            if "GSDONE" in txt:
                done = True
                break
            if st in ("exited", "offline") and time.time() - state["t0"] > 300:
                log(f"instance status {st}; stopping")
                break
        res = [l[4:] for l in txt.splitlines() if l.startswith("GSR ")]
        open(os.path.join(a.out, "results.jsonl"), "w").write("\n".join(res) + "\n")
        log(f"{'DONE' if done else 'TIMEOUT/STOPPED'}: {len(res)} result records -> {a.out}/results.jsonl")
    finally:
        cleanup()


def killer():
    i = sys.argv.index("--kill-after")
    secs, iid = int(sys.argv[i + 1]), sys.argv[sys.argv.index("--iid") + 1]
    time.sleep(secs)
    destroy(iid)


if __name__ == "__main__":
    killer() if "--kill-after" in sys.argv else main()
