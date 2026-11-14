import sys, os, zipfile, shutil, csv, time, glob
z, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
opts = sys.argv[3:]
d = out + "_dir"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
zipfile.ZipFile(z).extractall(d)
for o in opts:
    if o == "nomodel":
        for f in glob.glob(d + "/model_*"): os.remove(f)
    if o.startswith("sol="): shutil.copy(o[4:], d + "/solution.py")
    if o.startswith("hook="): shutil.copy(o[5:], d + "/_test_hook.py")
sys.path.insert(0, d); os.chdir(d)
t0 = time.time()
import solution
rows = []
for b in solution.predict(os.environ["DATA"], batch_size=256):
    rows.extend(b)
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["rowid", "item"]); w.writerows(rows)
print("rows", len(rows), "wall %.1f" % (time.time() - t0), file=sys.stderr)
shutil.rmtree(d, ignore_errors=True)
