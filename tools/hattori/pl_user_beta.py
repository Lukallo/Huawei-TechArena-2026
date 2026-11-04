# 服部:露出 = p_i^{β_u}(ユーザー別温度の人気方策)で、観測の再表示率・ペア共起の超過を説明できるか。
# 使い方:python -I tools/hattori/pl_user_beta.py <data_dir>
import sys, numpy as np
rng = np.random.default_rng(1)
D = sys.argv[1]; tr = np.load(f"{D}/train.npz"); ev = np.load(f"{D}/eval.npz")
S = np.vstack([tr["r_item"].reshape(-1, 10), ev["r_item"].reshape(-1, 10)]).astype(np.int64)
U = np.concatenate([tr["e_user"][tr["r_ev"].reshape(-1, 10)[:, 0]], ev["e_user"][ev["r_ev"].reshape(-1, 10)[:, 0]]])
NI = 50000; n_i = np.bincount(S.ravel(), minlength=NI).astype(float); p = n_i / n_i.sum(); lp = np.log(p)
# 1) β grid -> E_β[log p]
B = np.linspace(-1, 3, 401)
E = np.array([(np.exp(b * lp - (b * lp).max()) * lp).sum() / np.exp(b * lp - (b * lp).max()).sum() for b in B])
nu = np.bincount(U, minlength=U.max() + 1); mu = np.bincount(U, lp[S].mean(1), minlength=U.max() + 1) / np.maximum(nu, 1)
beta_u = np.interp(mu, E, B)  # E is increasing in β
print(f"β_u quantiles (users with >=5 events): {np.quantile(beta_u[nu >= 5], [.05, .25, .5, .75, .95]).round(3)}")
# NB: the moment estimate includes sampling noise; shrink toward 1 by the reliability (split-half corr 0.75 from pl_user_tilt.py)
# 2) simulate with per-user β (binned)
bins = np.quantile(beta_u[U], np.linspace(0, 1, 41)); g = np.clip(np.searchsorted(bins, beta_u[U]) - 1, 0, 39)
def sim(shrink):
    Sim = np.empty_like(S)
    for j in range(40):
        idx = np.where(g == j)[0]
        if not len(idx): continue
        b = 1 + shrink * (np.median(beta_u[U][idx]) - 1)
        w = np.exp(b * lp - (b * lp).max()); cdf = np.cumsum(w); cdf /= cdf[-1]
        todo = idx
        while len(todo):
            d = np.searchsorted(cdf, rng.random((len(todo), 10)))
            s = np.sort(d, 1); dup = (s[:, 1:] == s[:, :-1]).any(1)
            Sim[todo[~dup]] = d[~dup]; todo = todo[dup]
    return Sim
def reshow(Sx):
    key = np.repeat(U.astype(np.int64), 10) * NI + Sx.ravel()
    _, c = np.unique(key, return_counts=True); return (c - 1).sum() / len(key)
def ge5(Sx):
    s = np.sort(Sx, 1); a, b = np.triu_indices(10, 1); _, c = np.unique((s[:, a] * NI + s[:, b]).ravel(), return_counts=True)
    return int((c >= 5).sum())
print(f"observed: reshow {reshow(S):.5f}  pairs>=5 {ge5(S)}")
for sh in (0.0, 0.75, 1.0):
    Sm = sim(sh); print(f"sim user-β (shrink {sh}): reshow {reshow(Sm):.5f}  pairs>=5 {ge5(Sm)}")
