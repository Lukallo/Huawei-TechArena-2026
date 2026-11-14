#!/usr/bin/env python3
"""build_zip.sh --set k=v (issue #114): the value reaches config.json, the MANIFEST info, the final `== build_zip:` line
and predict's first `settings {...}` log line; an unknown key or a mistyped value fails with a `!!` line BEFORE any
heavy work; a build without --set keeps config.json `{"settings": {}}` and no "settings" in the MANIFEST info.

  python venue/solution/test_build_set.py [--work DIR] [--keep]

VENUE_PY / VENUE_WORK from the environment are respected (default: this python, DIR/venue_work).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
FAILS = []


def ok(name, cond, why=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {'' if cond else why}")
    if not cond:
        FAILS.append(name)


def build(d, z, *sets):
    env = dict(os.environ)
    env.setdefault("VENUE_PY", PY)
    return subprocess.run(["bash", os.path.join(HERE, "build_zip.sh"), d, "--out", z, "--fast", *sets],
                          capture_output=True, text=True, env=env)


def manifest_info(zf):
    return json.loads(zf.read("MANIFEST.md5").decode().rstrip("\n").splitlines()[-1][2:])


def predict_settings_line(z, d, w):
    """Unpack the zip, run predict() in a fresh process, return its first `settings {...}` log line."""
    ud = os.path.join(w, "unz_" + os.path.basename(z))
    shutil.rmtree(ud, ignore_errors=True)
    zipfile.ZipFile(z).extractall(ud)
    code = ("import os, sys; sys.path.insert(0, sys.argv[1]); import solution\n"
            "next(iter(solution.predict(sys.argv[2], 256))); sys.stderr.flush(); os._exit(0)\n")
    r = subprocess.run([PY, "-c", code, ud, d], capture_output=True, text=True, timeout=300)
    return next((ln for ln in r.stderr.splitlines() if " settings {" in ln), "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.path.join(os.path.expanduser("~"), "e2e_logs", "solution", "build_set"))
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    w = a.work
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    os.environ.setdefault("VENUE_WORK", os.path.join(w, "venue_work"))

    # 1. fail fast: unknown key / bad type / no '=' -> rc != 0, a '!!' line, prepare + training never started
    for bad in (["--set", "no_such_key=1"], ["--set", "cold_k=1.5"], ["--set", "appeal_alpha=abc"],
                ["--set", "cold_k"]):
        r = build(os.path.join(w, "no_round_needed"), os.path.join(w, "bad.zip"), *bad)
        ok(f"reject {bad[1]!r}", r.returncode != 0 and "!!" in r.stdout and "== build_zip: data" not in r.stdout
           and not os.path.exists(os.path.join(w, "bad.zip")), f"rc {r.returncode} out {r.stdout[-400:]!r}")

    # 2. a real build with --set, then the default build (same data: the model comes from the checkpoint)
    d = os.path.join(w, "r")
    r = subprocess.run([PY, os.path.join(HERE, "make_round.py"), d, "--rows", "1500", "--users", "600", "--items",
                        "150"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    z = os.path.join(w, "set.zip")
    r = build(d, z, "--set", "appeal_alpha=0.5", "--set", "cold_k=20")
    ok("build --set rc 0", r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:])
    if r.returncode == 0:
        last = [ln for ln in r.stdout.splitlines() if ln.startswith("== build_zip: ")][-1]
        ok("final line shows settings", last.endswith('settings {"appeal_alpha": 0.5, "cold_k": 20}'), last)
        zf = zipfile.ZipFile(z)
        cfg = json.loads(zf.read("config.json"))["settings"]
        ok("config.json typed", cfg == {"appeal_alpha": 0.5, "cold_k": 20} and type(cfg["appeal_alpha"]) is float
           and type(cfg["cold_k"]) is int, cfg)
        ok("MANIFEST info settings", manifest_info(zf).get("settings") == {"appeal_alpha": 0.5, "cold_k": 20},
           manifest_info(zf))
        ln = predict_settings_line(z, d, w)
        ok("predict log settings", "'appeal_alpha': 0.5" in ln and "'cold_k': 20" in ln, repr(ln[:300]))

    z0 = os.path.join(w, "default.zip")
    r = build(d, z0)
    ok("build default rc 0", r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:])
    if r.returncode == 0:
        last = [ln for ln in r.stdout.splitlines() if ln.startswith("== build_zip: ")][-1]
        zf = zipfile.ZipFile(z0)
        ok("default: config.json empty", json.loads(zf.read("config.json")) == {"settings": {}})
        ok("default: no settings in MANIFEST / final line", "settings" not in manifest_info(zf) and
           "settings" not in last, last)

    print(f"BUILD SET TESTS {'FAIL ' + ' '.join(FAILS) if FAILS else 'PASS'}")
    if not a.keep:
        shutil.rmtree(w, ignore_errors=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
