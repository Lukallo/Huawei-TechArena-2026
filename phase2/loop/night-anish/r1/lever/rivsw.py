# Honest check of the EXISTING rival switch: rows where r3 != ship (default pick). Split by the ship pick's f_pool.
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r1/lever')
from seg import load, boot, mean_se
for Td in [float(a) for a in sys.argv[1:]]:
    t, d = load(Td); ix = d.set_index(['rowid', 'item'])
    t['fs'] = [ix.f_pool.get((a, b), np.nan) for a, b in zip(t.rowid, t.ship)]
    t['ns'] = [ix.nclk.get((a, b), 0) for a, b in zip(t.rowid, t.ship)]
    t['n3'] = [ix.nclk.get((a, b), 0) for a, b in zip(t.rowid, t.r3)]
    sw = t[t.r3 != t.ship]
    print(f'=== T={Td}: switched rows {len(sw)} ({len(sw)/len(t)*100:.1f}%)')
    for lo, hi, nm in [(-1, 0, 'ship f=0'), (0, 0.5, '0<f<=0.5'), (0.5, 1.01, 'f>0.5')]:
        g = sw[(sw.fs > lo) & (sw.fs <= hi)]
        if not len(g): continue
        U = g.u.values; son = np.array([a in s for a, s in zip(g.ship, g.slate)]); ron = np.array([a in s for a, s in zip(g.r3, g.slate)])
        sw_ = (g.ship == g.click).values; rw = (g.r3 == g.click).values; b = son & ron
        print(f' {nm:9s} n={len(g)} ship on {son.mean()*100:.0f}% r3 on {ron.mean()*100:.0f}% | dLB(r3-ship) rows {(rw.mean()-sw_.mean())*100:+.1f} ({boot(U, rw.astype(float)-sw_):.1f}) '
              f'-> overall {(rw.sum()-sw_.sum())/len(t)*100:+.2f} | h2h n={b.sum()} d {(rw[b].mean()-sw_[b].mean())*100 if b.sum() else 0:+.1f}'
              f' | CF keep ship|ship on {mean_se(U[son], sw_[son])} ; CF switch r3|r3 on & ship off {mean_se(U[ron&~son], rw[ron&~son])}')
