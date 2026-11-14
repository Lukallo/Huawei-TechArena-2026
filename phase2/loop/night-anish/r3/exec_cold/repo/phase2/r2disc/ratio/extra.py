import sys, numpy as np, pandas as pd
from score_r import *
for Td in sys.argv[1:]:
    te, rr, co = prep(Td); rng = np.random.default_rng(5)
    P = {'shipped': choose(te, te.p.values, 9e9, te.p.values)}
    for dl in [0.0, 0.05, 0.1, 0.15, 0.2]: P[f'm4 d{dl}'] = choose(te, te.p.values, dl, te.p.values)
    r = te.rowid.values; pcs = pd.Series(te.pc.values[te.is_ship.values], index=r[te.is_ship.values]).reindex(r).values
    # Dinkelbach on the model's own predicted N, D (no labels): lam <- sum(pc*c*p)/sum(pc) of the argmax policy
    for dl in [0.0, 0.1]:
        lam = 0.5
        for it in range(8):
            obj = te.pc.values * (0.92 * te.p.values - lam); pk = choose(te, obj, dl, obj / pcs)
            new = float((pk.pc * 0.92 * pk.p).sum() / pk.pc.sum())
            if abs(new - lam) < 1e-4: break
            lam = new
        print(f'T={Td} Dinkelbach fixed point (warm rows, c=0.92, gate {dl}): lambda* = {lam:.3f} after {it+1} iterations')
        P[f'ratio lam* d{dl}'] = pk
    E = {k: evaluate(pk) for k, pk in P.items()}
    out = []
    for k, pk in P.items():
        o = dict(pol=k, c=E[k][1], S=100 * E[k][0].N.sum() / E[k][0].D.sum())
        for kap in [0.0, 0.5]:
            a, _ = evaluate(pk, kappa=kap, c=E[k][1]); o[f'S_k{kap}'] = 100 * a.N.sum() / a.D.sum()
        for ref in ['m4 d0.1', 'shipped']:
            d = ratio_diff(E[k][0], E[ref][0], rng); o.update({f'dS_{ref}': d[0], f'se_{ref}': d[1], f'h0_{ref}': d[2], f'h1_{ref}': d[3]})
        hh = h2h(pk, P['m4 d0.1'], rng); o.update(h2h_n=hh[0], h2h_d=hh[1], h2h_se=hh[2])
        out.append(o)
    print(pd.DataFrame(out).round(2).to_string())
    # where do mode-4's extra clicks come from / what are they worth
    pk = P['m4 d0.1']; off = pk[pk.on_slate == 0]
    print(f'T={Td} mode4 off-slate picks: {len(off)} rows ({100*len(off)/len(pk):.1f}%), mean modelled click gain on their no-click rows g={off.g[off.clicked==0].mean():.3f}, mean c*p there={0.92*off.p.mean():.3f}; on-slate won/clicked={pk.y[(pk.on_slate==1)].sum()/pk.clicked[pk.on_slate==1].sum():.3f}')
