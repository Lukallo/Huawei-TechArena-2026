# Confirm run per PREREG.md: three paired comparisons x {LB, h2h, CFV} on T=3 and T=4.
import sys, numpy as np, pandas as pd
Y = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r2/yard/'
sys.path.insert(0, Y); from yard import Yard, ev, cv, R0, DAY, br
from seg_boot import boot
lag = int(sys.argv[1]) if len(sys.argv) > 1 else 0
R3 = dict(mode='rival', rival_thr=0.7, tie_decay=0.95)
res = []
for Td in [3.0, 4.0]:
    T = R0 + int(Td * DAY); fb = []; own = {}; xp = []
    for u, E in ev.items():
        for k, (ts, sl, c, r1, rowid, ours) in enumerate(E):
            if ts < T:
                eid = rowid or f'{u}_{k}'
                fb.append(dict(user_id=u, timestamp=ts, displayed_items=list(sl), clicked_item=c, event_id=eid))
                if ours: own[eid] = ours
            elif r1 and c is not None: xp.append((rowid, u, ts))
    anc = br.pick(fb, cv, xp, mode='shipped')
    r3 = br.pick(fb, cv, xp, own_prev=own, tie_consensus=0.0, **R3); d = br.LAST['d'].drop_duplicates(['rowid', 'item'])
    tc = br.pick(fb, cv, xp, own_prev=own, tie_consensus=0.7, **R3)
    # trap rule (r1/lever rule_a, thr 0.7, lead <= 1)
    ix = d.set_index(['rowid', 'item'])
    c = d[(d.nclk > 0) & (d.f_pool > 0.7)].copy(); c['r3'] = c.rowid.map(r3)
    c = c[c.item != c.r3].sort_values(['rowid', 'nclk', 'f_pool', 'dsum'], ascending=[True, False, False, False]).groupby('rowid').first()
    trap = dict(r3); ctl = dict(r3); rng = np.random.default_rng(7)
    pc = d[d.nclk > 0].groupby('rowid').item.apply(list).to_dict(); ng = 0
    for rid, p in r3.items():
        f3 = ix.f_pool.get((rid, p), np.nan)
        if rid in c.index and 0 < f3 <= 0.5 and ix.nclk.get((rid, p), 0) - c.at[rid, 'nclk'] <= 1:
            trap[rid] = c.at[rid, 'item']; ng += 1
            o = [i for i in pc.get(rid, []) if i != p]; ctl[rid] = o[rng.integers(len(o))] if o else p
    y = Yard(Td, lag=lag); t = y.test
    t = t[t.rowid.isin(set(anc))].reset_index(drop=True); y.test = t
    U = t.u.values
    def ev_pol(pk):
        V, ON = y.value(pk); W = np.array([pk.get(r) == ck for r, ck in zip(t.rowid, t.click)], float)
        it = np.array([pk.get(r) for r in t.rowid], dtype=object); return V, ON, W, it
    P = {k: ev_pol(v) for k, v in dict(anchor=anc, r3=r3, r3tc=tc, trap=trap, ctl=ctl).items()}
    print(f'T={Td} lag={lag}: warm rows {len(t)}, trap switched {ng}')
    for k, (V, ON, W, it) in P.items():
        print(f'  {k:7s} on-slate {ON.mean()*100:.2f}  LB {W.mean()*100:.2f}  CFV {V.mean()*100:.2f} ({boot(U, V):.2f})  mean q off-slate {np.nanmean(V[~ON])*100 if (~ON).any() else 0:.1f}')
    for name, b, a in [('(1) r3 - anchor', 'r3', 'anchor'), ('(2) r3+tc0.7 - r3', 'r3tc', 'r3'), ('(3) trap - r3', 'trap', 'r3'), ('    ctl - r3', 'ctl', 'r3')]:
        Vb, Ob, Wb, ib = P[b]; Va, Oa, Wa, ia = P[a]; dif = ib != ia; both = dif & Oa & Ob
        dl = (Wb - Wa); dv = (Vb - Va)
        r = dict(T=Td, cmp=name.strip(), differ=dif.sum(), dLB=dl.mean()*100, seLB=boot(U, dl), h2h_n=both.sum(),
                 h2h=dl[both].mean()*100 if both.any() else np.nan, se_h2h=boot(U[both], dl[both]) if both.sum() > 5 else np.nan,
                 dCFV=dv.mean()*100, seCFV=boot(U, dv),
                 cfv_per_switch=dv[dif].mean()*100 if dif.any() else np.nan)
        res.append(r)
        print(f'  {name:20s} differ {r["differ"]:5d} | dLB {r["dLB"]:+.2f} ({r["seLB"]:.2f}) | h2h n={r["h2h_n"]} {r["h2h"]:+.1f} ({r["se_h2h"]:.1f}) | '
              f'dCFV {r["dCFV"]:+.2f} ({r["seCFV"]:.2f})  [per differing row {r["cfv_per_switch"]:+.1f}]', flush=True)
    # extra calibration subset: our offer never clicked by the user and not a global top-20 item (most likely only we showed it)
    gs = y.Gt['gsh']; top20 = set(i for i, _ in sorted(gs.items(), key=lambda x: -x[1])[:20])
    m = [(o in s) and (o not in top20) and ((y.states[u].st.get(o) or [0, 0])[1] == 0 if u in y.states else True)
         for u, o, s in zip(t.u, t.our_r1, t.slate)]
    s = t[m]; pr = np.array([y.pred_on(r, o) for r, o in zip(s.rowid, s.our_r1)]); wn = (s.our_r1 == s.click).values.astype(float)
    print(f'  calib, our offer never clicked & not global top-20: n={len(s)} pred {pr.mean()*100:.2f} real {wn.mean()*100:.2f} ({boot(s.u.values, wn):.2f})')
pd.DataFrame(res).to_csv(Y + f'confirm_lag{lag}.csv', index=False)
