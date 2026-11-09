#!/usr/bin/env python3
"""N2 random-partition control (jules 20:58): users with exposure assigned to 5 parts uniformly at random (rng 0) with the SAME part sizes
as the real segments; same config / seed / rounds as the experts; scored with the SAME w_k(u) vectors. Reads (pre-registered bar):
MoE - control, MoE - RANDOM-MoE (segment effect), RANDOM-MoE - control; plus within-event AUC and w entropy / max."""
import os, sys, multiprocessing as mp, numpy as np, pandas as pd
sys.argv = ["x"]; import importlib.util
sp_ = importlib.util.spec_from_file_location("N", "box/box5_n2_moe.py"); N = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(N)
KS, W, seg, has, Wm, us, utr, K = N.KS, N.W, N.seg, N.has, N.Wm, N.us, N.utr, N.K
rnd = np.full(len(seg), -1); hu = np.flatnonzero(has); rnd[hu] = np.random.default_rng(0).permutation(seg[hu])   # same sizes, random users
assert (np.bincount(rnd[hu], minlength=KS) == np.bincount(seg[hu], minlength=KS)).all()
def fit(k):
    import lightgbm as lgb
    out = f"{W}/raw_r{k}.npy"
    if os.path.exists(out): return out
    X = np.load(K + "v_Xtr.npy", mmap_mode="r"); ytr = np.load(K + "v_ytr.npy"); idx = np.flatnonzero(rnd[utr] == k)
    m = lgb.train(dict(N.CFG, num_threads=12), lgb.Dataset(np.ascontiguousarray(X[idx]), ytr[idx]), 1500)
    np.save(out, m.predict(np.load(K + "v_Xva.npy", mmap_mode="r"), raw_score=True)); return out
if __name__ == "__main__":
    with mp.get_context("fork").Pool(KS) as P: P.map(fit, range(KS))
    import time
    while not all(os.path.exists(f"{W}/raw_{n}.npy") for n in ["ctl"] + [f"e{k}" for k in range(KS)]): time.sleep(20)
    from sklearn.metrics import roc_auc_score as AUC
    Z = N.Z; vri, y = N.vri, N.y; Rva = N.Rva; pos = pd.Series(np.arange(len(Rva)), index=Rva).loc[vri].values
    ctl = np.load(f"{W}/raw_ctl.npy")[pos]; Ee = np.column_stack([np.load(f"{W}/raw_e{k}.npy") for k in range(KS)])[pos]; Er = np.column_stack([np.load(f"{W}/raw_r{k}.npy") for k in range(KS)])[pos]
    wv = Wm[us[vri]]; moe = (wv * Ee).sum(1); rmoe = (wv * Er).sum(1)
    np.save(f"{W}/box5_n2_moe_va_pool.npy", moe); np.save(f"{W}/box5_n2_rmoe_va_pool.npy", rmoe); np.save(f"{W}/box5_n2_ctl_va_pool.npy", ctl)
    E = len(y) // 10; rng = np.random.default_rng(0); halves = []
    for _ in range(2): h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
    r10 = np.arange(10)
    def boot(a, b, n=300, seed=1):
        rb = np.random.default_rng(seed); ei = np.arange(E)
        bs = np.array([(lambda i: AUC(y[i], a[i]) - AUC(y[i], b[i]))((e[:, None] * 10 + r10).ravel()) for e in (ei[rb.integers(0, E, E)] for _ in range(n))])
        return (bs > 0).mean(), np.percentile(bs, 10)
    def within(s):   # within-event AUC: rank within event, pooled
        rk = s.reshape(-1, 10).argsort(1).argsort(1).ravel().astype(float); return AUC(y, rk + 1e-9 * np.random.default_rng(5).random(len(rk)))
    for name, a, b in (("MoE - control", moe, ctl), ("MoE - RANDOM-MoE (segment effect)", moe, rmoe), ("RANDOM-MoE - control (bagging / size)", rmoe, ctl)):
        d = AUC(y, a) - AUC(y, b); hv = [AUC(y[h], a[h]) - AUC(y[h], b[h]) for h in halves]; Pb, q = boot(a, b)
        N.say(f"{name}: {d:+.6f} | halves [{' '.join(f'{x:+.6f}' for x in hv)}] | boot P {Pb:.3f} p10 {q:+.6f} | within-event AUC delta {within(a) - within(b):+.6f}")
    N.say(f"AUCs: MoE {AUC(y, moe):.6f} RANDOM-MoE {AUC(y, rmoe):.6f} control {AUC(y, ctl):.6f}")
    ent = -(wv * np.log(wv + 1e-12)).sum(1)[::10]; N.say(f"w over val users: mean entropy {ent.mean():.3f} (uniform {np.log(KS):.3f}), mean max {wv.max(1)[::10].mean():.3f}, max of max {wv.max(1).max():.3f}")
