"""Fresh-process run of a solution copy + independent validation.
python run1.py SOL_DIR DATA_DIR OUT_CSV [CONFIG_JSON|-] [PATCH_PY|-]
PATCH_PY is exec'd after importing solution (monkeypatching), with `solution` in scope."""
import sys, os, csv, json, time, importlib
sol, data, out = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = sys.argv[4] if len(sys.argv) > 4 else "-"
patch = sys.argv[5] if len(sys.argv) > 5 else "-"
cp = os.path.join(sol, "config.json")
if cfg != "-":
    open(cp, "w").write(cfg)
elif os.path.exists(cp):
    os.remove(cp)
t0 = time.time()
sys.path.insert(0, sol)
import solution
if patch != "-":
    exec(open(patch).read(), {"solution": solution, "__name__": "patch"})
rows, first = [], None
for b in solution.predict(data, 256):
    if first is None:
        first = time.time() - t0
    rows += list(b)
wall = time.time() - t0
# independent validation
cat = {}
with open(os.path.join(data, "catalog.csv"), newline="") as fh:
    for r in csv.DictReader(fh):
        a = float(r["valid_from"]) if r["valid_from"] else float("-inf")
        b = float(r["valid_to"]) if r["valid_to"] else float("inf")
        cat.setdefault(r["itemID"], []).append((a, b))
xp = {}
with open(os.path.join(data, "x_pred.csv"), newline="") as fh:
    for r in csv.DictReader(fh):
        xp[r["rowid"]] = float(r["timestamp"])
ids = [r for r, _ in rows]
dup = len(ids) - len(set(ids))
off = sum(1 for _, i in rows if i not in cat)
inval = sum(1 for r, i in rows if i in cat and not any(a <= xp.get(r, -1) < b for a, b in cat[i]))
types = {(type(r).__name__, type(i).__name__) for r, i in rows}
missing = len(set(xp) - set(ids))
extra = len(set(ids) - set(xp))
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["rowid", "itemID"]); w.writerows(rows)
res = dict(rows=len(rows), dup=dup, off_cat=off, invalid=inval, missing=missing, extra=extra, types=sorted(types),
           wall=round(wall, 1), first_batch=round(first or -1, 1), out=out)
print("RESULT", json.dumps(res), flush=True)
os._exit(0)
