# 服部:ユーザーごとの露出の「人気寄り度」(表示アイテムの mean log p_i)の安定性と、クリック率との関係。
# 使い方:python -I tools/hattori/pl_user_tilt.py <data_dir>
import sys, numpy as np
D = sys.argv[1]; tr = np.load(f"{D}/train.npz"); ev = np.load(f"{D}/eval.npz")
S = np.vstack([tr["r_item"].reshape(-1, 10), ev["r_item"].reshape(-1, 10)])
n_i = np.bincount(S.ravel(), minlength=50000).astype(float); lp = np.log(n_i / n_i.sum())
St = tr["r_item"].reshape(-1, 10); u = tr["e_user"][tr["r_ev"].reshape(-1, 10)[:, 0]]
ts = tr["e_ts"][tr["r_ev"].reshape(-1, 10)[:, 0]]
c = tr["r_click"].reshape(-1, 10); has = c.sum(1) > 0
m_ev = lp[St].mean(1)                       # event-level tilt
# within-event: is the clicked item more popular than the slate mean? (clicked events)
ci = c.argmax(1)
d = lp[St[np.arange(len(St)), ci]] - m_ev
print(f"clicked item log p minus slate mean: mean {d[has].mean():+.4f} (sd of within-slate log p {lp[St].std(1).mean():.4f})")
# split-half stability of user tilt: odd vs even events of each user (by time)
o = np.lexsort((ts, u)); uo = u[o]; rk = np.arange(len(uo)) - np.searchsorted(uo, uo)
h = rk % 2
def umean(x, msk):
    s = np.bincount(uo[msk], x[o][msk], minlength=54456); n = np.bincount(uo[msk], minlength=54456); return s, n
s0, n0 = umean(m_ev, h == 0); s1, n1 = umean(m_ev, h == 1)
k = (n0 >= 5) & (n1 >= 5)
a, b = s0[k] / n0[k], s1[k] / n1[k]
print(f"split-half corr of user tilt (users with >=5+5 events, n={k.sum()}): {np.corrcoef(a, b)[0,1]:+.4f}")
# null: shuffle the events across users
perm = np.random.default_rng(0).permutation(len(m_ev)); mp = m_ev[perm]
s0p, _ = np.bincount(uo[h == 0], mp[o][h == 0], minlength=54456), 0; s1p = np.bincount(uo[h == 1], mp[o][h == 1], minlength=54456)
print(f"null (events shuffled across users): {np.corrcoef(s0p[k]/n0[k], s1p[k]/n1[k])[0,1]:+.4f}")
# relation to user has-click rate and to the event's own has-click
tilt = (s0 + s1) / np.maximum(n0 + n1, 1); nn = n0 + n1
hc = np.bincount(u, has.astype(float), minlength=54456) / np.maximum(np.bincount(u, minlength=54456), 1)
kk = nn >= 10
print(f"corr(user tilt, user has-click rate), users >=10 events n={kk.sum()}: {np.corrcoef(tilt[kk], hc[kk])[0,1]:+.4f}")
# event-level: has-click ~ event tilt, within user (demeaned)
dm = m_ev - tilt[u]; hd = has - hc[u]
print(f"corr(event tilt - user tilt, has-click - user rate): {np.corrcoef(dm, hd)[0,1]:+.4f}")
# deciles of user tilt vs has-click
q = np.quantile(tilt[kk], np.linspace(0, 1, 11)); g = np.clip(np.searchsorted(q, tilt[kk]) - 1, 0, 9)
print("user tilt decile -> mean has-click rate:", " ".join(f"{hc[kk][g == j].mean():.3f}" for j in range(10)))
