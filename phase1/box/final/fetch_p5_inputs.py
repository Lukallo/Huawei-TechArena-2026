#!/usr/bin/env python3
"""Fetch every input of P5 (and so of RAY / P9 / P11c, which build on it) from the GitHub releases into the LOCAL paths the build
scripts read, md5-verified, so the byte-identical rebuild of MANIFEST_P5.md / MANIFEST_RAY.md runs on any host (box3 17:4x, after box1
17:42 found the paths box3-local). Source of truth: box/final/MANIFEST_P5_inputs.json (96 inputs: local_path, md5, release_asset).
Each downloaded file is placed at its local_path, the way the build reads it.
Organiser data (data/train.npz, data/eval.npz) is not fetched; it must already be in data/.
  python box/final/fetch_p5_inputs.py            # dry run: lists what is missing / mismatched
  FETCH=1 python box/final/fetch_p5_inputs.py    # download the missing ones (box/ghrel.py, needs GH token like the boxes)
Then: cp box/final/kept_combo14a_local.json box/work/box3/repro/ ; python3.12 -m venv v && v/bin/pip install -r box/final/requirements-lock.txt
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
J = json.load(open("box/final/MANIFEST_P5_inputs.json"))
todo, ok, bad = [], 0, []
for r in J["inputs"]:
    p, want, rel = r["local_path"], r["md5"], r["release_asset"]
    if rel == "organiser data":
        if not os.path.exists(p): bad.append(f"{p}: organiser data missing (place it in data/)")
        continue
    if os.path.exists(p) and md5(p) == want: ok += 1; continue
    todo.append((p, want, rel))
print(f"{ok} inputs already present and md5-correct; {len(todo)} to fetch; {len(bad)} problems")
for b in bad: print("  !", b)
for p, want, rel in todo: print(f"  fetch {rel} -> {p} ({want[:8]})")
if os.environ.get("FETCH") != "1" or not todo: sys.exit(0)
for p, want, rel in todo:
    tag, name = rel.split(":", 1); d = tempfile.mkdtemp(prefix="p5in_")
    subprocess.run([sys.executable, os.path.abspath("box/ghrel.py"), "download", tag, name], cwd=d, check=True, stdout=subprocess.DEVNULL)
    got = md5(os.path.join(d, name)); assert got == want, f"{name}: md5 {got[:8]} != {want[:8]}"
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True); shutil.move(os.path.join(d, name), p); shutil.rmtree(d, ignore_errors=True)
    print(f"  ok {p} {want[:8]}")
print("all inputs in place")
