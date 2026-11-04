# Is train.npz row order == train.csv data-row order? Compare timestamp (via e_ts[r_ev]) and clicked for every row; also save the
# rowid -> train row mapping as uint64 of the first 16 hex chars after 'row_' (collision check) if the order matches.
import numpy as np, pandas as pd
T = np.load('data/train.npz'); ts = T['e_ts'][T['r_ev']]; ck = T['r_click']
pos = 0; bad = 0; hs = []
for ch in pd.read_csv('C:/Users/luka/Documents/2026 Huawei TechArena/train.csv', usecols=['rowid', 'timestamp', 'clicked'], chunksize=1_000_000):
    n = len(ch); bad += int((ch['timestamp'].to_numpy() != ts[pos:pos + n]).sum() + (ch['clicked'].to_numpy() != ck[pos:pos + n]).sum())
    hs.append(np.array([int(r[4:20], 16) for r in ch['rowid'].to_numpy()], dtype=np.uint64)); pos += n
h = np.concatenate(hs); print(f'rows csv {pos:,} npz {len(ts):,}; mismatches (ts or clicked) {bad:,}; rowid64 unique {len(np.unique(h)) == len(h)}')
np.save('work_c5/frames/train_rowid64.npy', h)
