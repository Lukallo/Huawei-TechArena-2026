"""usage: run_cands.py SOLUTION.py INPUT_DIR OUT_DIR [names...]  -> OUT_DIR/<name>.csv for each config in cands.json"""
import sys, os, json, time, importlib.util
sol, inp, out = sys.argv[1:4]; names = sys.argv[4:]
C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cands.json')))
spec = importlib.util.spec_from_file_location('sol', sol); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
os.makedirs(out, exist_ok=True)
for n in (names or list(C)):
    s = dict(m.SETTINGS); s.update(C[n]); t = time.time()
    r = m._picks(inp, s)
    r.to_csv(os.path.join(out, n + '.csv'), index=False)
    print(f'{n}: {len(r)} rows, {r.itemID.nunique()} items, {time.time() - t:.1f}s', flush=True)
