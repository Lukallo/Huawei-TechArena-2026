import sys, time, csv
t0 = time.time()
sys.path.insert(0, sys.argv[1])
import solution
rows, seen = [], set()
for batch in solution.predict(sys.argv[2]):
    for r, i in batch:
        assert isinstance(r, str) and isinstance(i, str) and r not in seen
        seen.add(r); rows.append((r, i))
with open(sys.argv[3], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["rowid", "itemID"]); w.writerows(rows)
print(f"rows {len(rows)} in {time.time() - t0:.1f}s", file=sys.stderr)
