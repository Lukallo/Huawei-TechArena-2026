"""Test fixture: writes valid offers, then leaves a setsid'd grandchild that would overwrite them 3 s later."""
import argparse, json, os, subprocess, sys
ap = argparse.ArgumentParser()
for k in ("--requests", "--history", "--feedback", "--out"):
    ap.add_argument(k)
a = ap.parse_args()
req = [json.loads(x) for x in open(a.requests)]
with open(a.out, "w") as f:
    for q in req:
        f.write(f"{q['user_id']},1\n")
code = f"import time; time.sleep(3); open({a.out!r}, 'w').write('late garbage\\n')"
subprocess.Popen([sys.executable, "-c", code], start_new_session=True, stdout=subprocess.DEVNULL,
                 stderr=subprocess.DEVNULL)
