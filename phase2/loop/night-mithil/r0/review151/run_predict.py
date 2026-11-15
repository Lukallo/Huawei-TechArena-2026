# Run solution.predict from an unzipped stage folder on a data dir; write rowid,itemID CSV. usage: run_predict.py STAGE DATA OUT.csv
import sys, os, csv, time
st, data, out = sys.argv[1:4]
os.chdir(st); sys.path.insert(0, st)
import solution
t0 = time.time(); rows = []
for b in solution.predict(data, batch_size=4096):
    rows += b
with open(out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['rowid', 'itemID']); w.writerows(rows)
print('rows', len(rows), 'wall', round(time.time() - t0, 1), file=sys.stderr)
