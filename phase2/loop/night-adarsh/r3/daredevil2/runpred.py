import sys, os, csv
d, data, out = sys.argv[1:4]
sys.path.insert(0, d); os.chdir(d)
import solution
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["rowid", "itemID"]); n = 0
    for b in solution.predict(data, batch_size=256): w.writerows(b); n += len(b)
print("ROWS", n, file=sys.stderr)
