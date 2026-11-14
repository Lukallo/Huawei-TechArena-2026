"""One-command config sweep for the between-rounds decision (laptop only).
Builds one zip per config from BASE_ZIP (only config.json changes), runs each on ROUND_INPUT in parallel
(each in its own process + temp dir), then scores all on LABELS with score_round.py (paired vs the FIRST config).

  python sweep.py BASE_ZIP ROUND_INPUT LABELS OUTDIR CONFIGS.json [--jobs 6]
CONFIGS.json: {"name": {settings...}, ...}  (full settings dicts; first entry = reference, e.g. what we submitted)
Outputs OUTDIR/p_<name>.csv, OUTDIR/log_<name>.txt, OUTDIR/RESULTS.txt.  ~40 s per config, parallel."""
import sys, os, json, zipfile, subprocess, argparse, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
for a in ("base", "inp", "labels", "out", "configs"): ap.add_argument(a)
ap.add_argument("--jobs", type=int, default=6)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfgs = json.load(open(a.configs))
RUN = r'''
import sys, os, zipfile, tempfile, csv
zp, data, out = sys.argv[1:4]
d = tempfile.mkdtemp(prefix="sw_"); zipfile.ZipFile(zp).extractall(d); sys.path.insert(0, d); os.chdir(d)
import solution
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["rowid", "itemID"]); n = 0
    for b in solution.predict(data, batch_size=256): w.writerows(b); n += len(b)
print("ROWS", n, file=sys.stderr)
'''
open(os.path.join(a.out, "_run.py"), "w").write(RUN)
def build(name, settings):
    zp = os.path.join(a.out, f"m_{name}.zip")
    zi = zipfile.ZipFile(a.base); zo = zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED)
    for n in zi.namelist():
        zo.writestr(n, json.dumps({"settings": settings}) if n == "config.json" else zi.read(n))
    zo.close(); return zp
def run(item):
    name, settings = item; zp = build(name, settings); out = os.path.join(a.out, f"p_{name}.csv")
    t = time.time()
    with open(os.path.join(a.out, f"log_{name}.txt"), "w") as lg:
        r = subprocess.run([sys.executable, os.path.join(a.out, "_run.py"), zp, a.inp, out], stderr=lg, stdout=lg)
    ok = r.returncode == 0 and "ROWS 75000" in open(os.path.join(a.out, f"log_{name}.txt")).read()
    print(f"{name:24s} {'ok' if ok else 'FAILED'} {time.time()-t:5.1f}s", flush=True); return name, ok
with ThreadPoolExecutor(a.jobs) as ex: res = list(ex.map(run, cfgs.items()))
good = [os.path.join(a.out, f"p_{n}.csv") for n, ok in res if ok]
r = subprocess.run([sys.executable, os.path.join(HERE, "score_round.py"), a.inp, a.labels] + good, capture_output=True, text=True)
txt = r.stdout + r.stderr
txt += "\nconfigs:\n" + "\n".join(f"  {n}: {json.dumps(s)}" for n, s in cfgs.items())
open(os.path.join(a.out, "RESULTS.txt"), "w").write(txt); print(txt)
