
import sys, os, zipfile, tempfile, csv
zp, data, out = sys.argv[1:4]
d = tempfile.mkdtemp(prefix="sw_"); zipfile.ZipFile(zp).extractall(d); sys.path.insert(0, d); os.chdir(d)
import solution
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["rowid", "itemID"]); n = 0
    for b in solution.predict(data, batch_size=256): w.writerows(b); n += len(b)
print("ROWS", n, file=sys.stderr)
