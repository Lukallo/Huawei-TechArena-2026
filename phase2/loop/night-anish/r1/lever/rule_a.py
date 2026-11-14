# Rule (a): on S rows (r3 pick 0<f<=0.5), switch to the high-f (>thr) valid past click when fav's click lead <= k.
# Paired dLB vs r3 on all warm rows (LB yardstick), plus honest CF value; control = same gate, switch to a random OTHER valid past click.
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r1/lever')
from seg import load, boot, alt_table
for Td in [3.0, 4.0]:
    t, d = load(Td); ix = d.set_index(['rowid', 'item'])
    t['n3'] = [ix.nclk.get((a, b), 0) for a, b in zip(t.rowid, t.r3)]
    U = t.u.values; w3 = (t.r3 == t.click).values; on3 = np.array([a in s for a, s in zip(t.r3, t.slate)])
    pc = d[d.nclk > 0].groupby('rowid').item.apply(list).to_dict()
    for thr in [0.7, 0.5]:
        A = alt_table(t, d, thr); tt = t.join(A.add_prefix('a_'), on='rowid')
        S = ((tt.f3 > 0) & (tt.f3 <= 0.5) & tt.a_item.notna()).values
        for k in [0, 1, 2]:
            g = S & ((tt.n3 - tt.a_nclk).values <= k)
            new = np.where(g, tt.a_item.values, tt.r3.values); wn = new == t.click.values
            onn = np.array([a in s for a, s in zip(new, t.slate)]); b = g & on3 & onn
            # honest CF: switched rows, value keep = fav win if fav on slate (else unknown -> use fav on-slate win rate in seg)
            cf_keep = w3[g & on3].mean(); cf_sw = wn[g & ~on3].mean()
            rng = np.random.default_rng(int(k + 10 * thr))
            ctl = np.array([(lambda o: o[rng.integers(len(o))] if o else r)([i for i in pc.get(rid, []) if i != r]) if gg else r
                            for rid, r, gg in zip(t.rowid, t.r3, g)], dtype=object)
            wc = ctl == t.click.values
            print(f'T={Td} thr={thr} lead<={k}: switched {g.sum()} ({g.mean()*100:.1f}%) on-slate {on3.mean()*100:.2f}->{onn.mean()*100:.2f} '
                  f'dLB {(wn.mean()-w3.mean())*100:+.2f} ({boot(U, wn.astype(float)-w3):.2f}) h2h n={b.sum()} d {(wn[b].mean()-w3[b].mean())*100:+.1f} '
                  f'| CF keep {cf_keep*100:.1f} vs switch {cf_sw*100:.1f} | control dLB {(wc.mean()-w3.mean())*100:+.2f} ({boot(U, wc.astype(float)-w3):.2f})', flush=True)
