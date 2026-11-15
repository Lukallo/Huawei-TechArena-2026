import sys, time, importlib.util, csv
spec=importlib.util.spec_from_file_location("sol", sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
t=time.time(); rows=[r for b in m.predict(sys.argv[2]) for r in b]
print("runtime_s", round(time.time()-t,1), file=sys.stderr)
with open(sys.argv[3],'w',newline='') as f:
    w=csv.writer(f); w.writerow(["rowid","itemID"]); w.writerows(rows)
