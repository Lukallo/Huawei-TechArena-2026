"""Pseudo next-round input from a round's labels: history = INPUT feedback + labelled game events before the cut,
x_pred = round rows at/after the cut.  usage: make_cut.py INPUT_DIR LABELS.csv CUT_DAY OUT_DIR"""
import sys, os, json, shutil, pandas as pd
inp, lab, cd, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(inp + '/round_config.json')); W0, W1 = cfg['window']; cut = int(W0 + cd * 86400)
fb = pd.read_parquet(inp + '/feedback_long.parquet')
try:
    L = pd.read_csv(lab, engine='pyarrow')
except Exception:
    L = pd.read_csv(lab)
g = L[(L.timestamp >= W0) & (L.timestamp < cut)]
g = g[~g.event_id.isin(set(fb.event_id))]
f2 = pd.concat([fb, g[fb.columns]], ignore_index=True)
f2.to_parquet(out + '/feedback_long.parquet', index=False)
x = pd.read_parquet(inp + '/x_pred.parquet'); x = x[x.timestamp >= cut]
x.to_parquet(out + '/x_pred.parquet', index=False); x.to_csv(out + '/x_pred.csv', index=False)
shutil.copy(inp + '/catalog.csv', out + '/catalog.csv')
for e in ('catalog.parquet',):
    if os.path.exists(inp + '/' + e): shutil.copy(inp + '/' + e, out + '/' + e)
cfg['window'] = [cut, W1]; json.dump(cfg, open(out + '/round_config.json', 'w'))
print(f'cut {cut} (day {cd}): history {len(fb)} + {len(g)} game lines ({g.event_id.nunique()} events), x_pred {len(x)} rows')
