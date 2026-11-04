# 服部:再表示の出どころ。表示アイテムが (a) そのユーザーの直近クリック履歴にある、(b) 以前のイベントで表示された(クリックなし)、の割合。
# 使い方:python -I tools/hattori/pl_reshow_src.py <data_dir>
import sys, numpy as np
D = sys.argv[1]; tr = np.load(f"{D}/train.npz")
NI = 50000
ev0 = tr["r_ev"].reshape(-1, 10)[:, 0]; S = tr["r_item"].reshape(-1, 10).astype(np.int64)
C = tr["r_click"].reshape(-1, 10); u = tr["e_user"][ev0]; ts = tr["e_ts"][ev0]
ho = tr["h_off"]; hi = tr["h_item"].astype(np.int64)
# (a) item in the event's own click history (<= 20 last clicks incl. warm-up)
lens = (ho[ev0 + 1] - ho[ev0]); evrep = np.repeat(np.arange(len(ev0)), lens)
# vectorised: build the history (event, item) key set
starts = ho[ev0]; tot = lens.sum()
pos = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens) + np.arange(tot)
hk = np.unique(evrep * NI + hi[pos])
rk = (np.repeat(np.arange(len(ev0)), 10) * NI + S.ravel())
inh = np.isin(rk, hk).reshape(-1, 10)
print(f"rows with item in own click history: {inh.mean():.4f}; CTR of those rows {C[inh].mean():.3f} vs others {C[~inh].mean():.3f}")
# (b) item shown to the same user in an EARLIER event (any)
o = np.lexsort((ts, u)); keys = (np.repeat(u[o].astype(np.int64), 10) * NI + S[o].ravel())
order = np.argsort(keys, kind="stable"); ks = keys[order]
first = np.r_[True, ks[1:] != ks[:-1]]; seen_before = np.empty_like(first); seen_before[order] = ~first
sb = seen_before.reshape(-1, 10); inh_o = inh[o]; C_o = C[o]
print(f"rows shown to this user before: {sb.mean():.4f}")
print(f"  of which in own click history: {(sb & inh_o).sum() / sb.sum():.3f}")
print(f"  CTR shown-before & in history {C_o[sb & inh_o].mean():.3f}; shown-before & not in history {C_o[sb & ~inh_o].mean():.3f}; new {C_o[~sb].mean():.3f}")
print(f"rows in history but not shown before (warm-up clicks): {(inh_o & ~sb).mean():.4f}")
