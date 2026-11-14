import numpy as np, pandas as pd
from common import *
R = pd.read_pickle(f'{HERE}/tab_T0.pkl'); c = R[R.clk]
w = (c.ours == c.win_item).astype(float)
print('ours realised round 2: level, user-bootstrap SE', boot_se(c.user.values, w, np.ones(len(c))))
# SE of the difference between two near-identical strategies (m2 vs ours) and D vs m2 on all clicked rows
wc = c[c.seg == 'warm']
for a, b in (('m2_w', 'ours_w'), ('D_w', 'm2_w'), ('D_w', 'R1_w')):
    m, s = boot_se(wc.user.values, wc[a].astype(float) - wc[b].astype(float), np.ones(len(wc)))
    print(a, '-', b, 'on warm clicked rows', round(m, 2), round(s, 2), '-> total points', round(m * len(wc) / len(c), 2), round(s * len(wc) / len(c), 2))
# day split of clicked rows share by segment
print((c.groupby('day').seg.value_counts(normalize=True).unstack() * 100).round(1).to_string())
