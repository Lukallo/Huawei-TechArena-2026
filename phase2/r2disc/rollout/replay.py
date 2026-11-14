# Prediction quality on the REAL test slates (emulation): the fresh model with
#   frozen state ('none')  vs  rolled-out state ('sim', N MC)  vs  oracle fresh state ('real' clicks fed back).
# Metrics on clicked rows of warm users whose clicked item is in the universe-or-generic: top-1 (argmax of P(item | click)
# == clicked) and mean log-likelihood of the clicked item; P(click) calibration + log-loss on all rows; by row index.
import sys, hashlib, numpy as np, pandas as pd
import rollout, emu
S_ = emu.S; R0 = emu.R0


def build_real(sim, Td):
    ev = pd.read_pickle(S_ + 'r2policy/ev.pkl'); T = R0 + int(Td * 86400)
    real = {}
    for u, E in ev.items():
        for (ts, sl, c, r1, rowid, ours) in E:
            if ts >= T and r1: real[rowid] = (sl, c)
    Un, S, K = sim.Un, sim.S, sim.K
    RM = np.zeros((Un, S, K), bool); RG = np.zeros((Un, S)); RC = np.full((Un, S), -1)
    for i in range(Un):
        pos = {it: k for k, it in enumerate(sim.uni[i])}
        for s in range(S):
            if not sim.act[i, s]: continue
            sl, c = real[sim.rowid[i, s]]
            for it in sl:
                k = pos.get(it)
                if k is None: RG[i, s] += 1
                else: RM[i, s, k] = True
            if c is not None: RC[i, s] = pos.get(c, K)
    return RM, RG, RC


def metrics(sim, RM, RG, RC, cond, pclick, pgen, label):
    K = sim.K; clk = sim.act & (RC >= 0); warm = sim.ship >= 0
    sel = clk & warm
    pc = np.where(RC[..., None] == np.arange(K)[None, None], cond, 0).sum(2); pc = np.where(RC == K, pgen / np.maximum(RG, 1), pc)
    top = (cond.argmax(2) == RC) & (cond.max(2) >= pgen / np.maximum(RG, 1))
    ll = np.log(np.maximum(pc, 1e-6))
    y = (RC >= 0)[sim.act].astype(float); p = np.clip(pclick[sim.act], 1e-6, 1 - 1e-6)
    half = np.array([int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u, _, _ in sim.users])[:, None] * np.ones_like(RC)
    byrow = ' '.join('%d:%.1f' % (s, top[:, s][sel[:, s]].mean() * 100) for s in range(min(sim.S, 9)) if sel[:, s].sum() > 100)
    print('%-8s n %d top1 %.2f (h0 %.2f h1 %.2f) LL %.4f | P(click) pred %.3f act %.3f logloss %.4f | top1 by row idx %s' % (
        label, sel.sum(), top[sel].mean() * 100, top[sel & (half == 0)].mean() * 100, top[sel & (half == 1)].mean() * 100, ll[sel].mean(),
        p.mean(), y.mean(), -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(), byrow))
    return top, ll, sel


if __name__ == '__main__':
    Td = float(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    fb, own, xp, lab, cv = emu.load(Td)
    mode = sys.argv[3] if len(sys.argv) > 3 else ''
    rollout.EXTRA = {'extra': True, 'gap': 'gap', 'age': 'age', 'lag': 'lag'}.get(mode, False)
    ev = rollout._events(fb, own); M, states = rollout.fit(ev, verbose=True, cv=cv, lag=mode in ('lag', 'lag0'))
    print('item coefs', np.round(M['bi'], 3)[-9:])
    sim = rollout.Sim(M, states, cv, xp, N=N)
    RM, RG, RC = build_real(sim, Td)
    out = {}
    for upd in (sys.argv[4].split(',') if len(sys.argv) > 4 else ['none', 'sim', 'clk', 'expo', 'real']):
        out[upd] = metrics(sim, RM, RG, RC, *sim.replay(RM, RG, RC, update=upd), label=upd)
    # paired difference rollout vs frozen, user bootstrap
    rng = np.random.default_rng(1); sel = out['none'][2]
    for a, b in [('sim', 'none'), ('clk', 'none'), ('expo', 'none'), ('real', 'none'), ('real', 'sim')]:
        if a not in out or b not in out: continue
        dt = ((out[a][0].astype(float) - out[b][0]) * sel).sum(1); dl = ((out[a][1] - out[b][1]) * sel).sum(1); n = sel.sum(1)
        g = np.stack([dt, dl, n], 1); g = g[n > 0]
        bs = np.array([(lambda x: (x[0] / x[2] * 100, x[1] / x[2]))(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(300)]).std(0)
        print(f'{a} - {b}: top1 %+.2f (SE %.2f)  LL %+.4f (SE %.4f)' % (dt.sum() / n.sum() * 100, bs[0], dl.sum() / n.sum(), bs[1]))
