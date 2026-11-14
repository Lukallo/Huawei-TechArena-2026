# Calibration of the yardstick model on OUR round-1 offers (on the slate by construction), held out: rows >= T.
import sys, pickle, numpy as np, pandas as pd
Y = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r2/yard/'
sys.path.insert(0, Y); from yard import Yard, R0, DAY
from seg_boot import boot
for Td in [float(a) for a in sys.argv[2:]]:
    lag = int(sys.argv[1])
    y = Yard(Td, lag=lag); t = y.test
    on = np.array([o in s for o, s in zip(t.our_r1, t.slate)]); print(f'T={Td} lag={lag}: train events {y.ntrain}, test rows {len(t)}, our offer on slate {on.mean()*100:.2f}%')
    t = t[on].copy()
    t['pred'] = [y.pred_on(r, o) for r, o in zip(t.rowid, t.our_r1)]; t['win'] = (t.our_r1 == t.click).astype(float)
    us = y.states
    t['f_o'] = [(lambda d, s: d[4] / s.npool if (d and s.npool) else 0.0)(us[u].st.get(o) if u in us else None, us.get(u)) for u, o in zip(t.u, t.our_r1)]
    t['nclk_o'] = [(lambda d: d[1] if d else 0)(us[u].st.get(o) if u in us else None) for u, o in zip(t.u, t.our_r1)]
    t['day'] = (t.ts - R0) // DAY
    def rep(name, m):
        s = t[m]; print(f'  {name:34s} n={len(s):6d} pred {s.pred.mean()*100:5.1f} real {s.win.mean()*100:5.1f} ({boot(s.u.values, s.win.values):.1f}) gap {(s.win-s.pred).mean()*100:+.1f} ({boot(s.u.values, (s.win-s.pred).values):.1f})')
    rep('all held-out', np.ones(len(t), bool))
    for dd in sorted(t.day.unique()): rep(f'day {dd}', (t.day == dd).values)
    rep('f_o==0 (no rival showed o before)', (t.f_o == 0).values)
    rep('f_o==0 & o a past click', ((t.f_o == 0) & (t.nclk_o > 0)).values)
    rep('f_o==0 & o never clicked', ((t.f_o == 0) & (t.nclk_o == 0)).values)
    rep('0<f_o<=0.5', ((t.f_o > 0) & (t.f_o <= 0.5)).values)
    rep('f_o>0.5', (t.f_o > 0.5).values)
    t['dec'] = pd.qcut(t.pred.rank(method='first'), 10, labels=False)
    print('  deciles (pred / real):', ' '.join(f'{g.pred.mean()*100:.0f}/{g.win.mean()*100:.0f}' for _, g in t.groupby('dec')))
    z = t[(t.f_o == 0) & (t.nclk_o > 0)].copy()
    if len(z) > 200:
        z['dec'] = pd.qcut(z.pred.rank(method='first'), 5, labels=False)
        print('  f_o==0 & past click, quintiles:', ' '.join(f'{g.pred.mean()*100:.0f}/{g.win.mean()*100:.0f}' for _, g in z.groupby('dec')))
    pickle.dump(dict(w=y.w, mu=y.mu, sd=y.sd), open(Y + f'model_T{Td}_lag{lag}.pkl', 'wb'))
    t.drop(columns=['slate']).to_pickle(Y + f'calib_T{Td}_lag{lag}.pkl')
