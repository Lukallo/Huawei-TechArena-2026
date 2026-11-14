# Emulation: feedback = pre-round + round-1 events < T (frozen), x_pred = ALL round-1 rows >= T (time order per user),
# scored on the clicked rows of warm users. Builds picks for mode 2 (shipped), mode 4 and the rollout policies.
import sys, time, hashlib, pickle, numpy as np, pandas as pd
import mode4, rollout
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I = 'C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0 = 1736380800


def load(Td):
    ev = pd.read_pickle(S + 'r2policy/ev.pkl')
    cat = pd.read_csv(I + 'catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
    T = R0 + int(Td * 86400); fb = []; own = {}; xp = []; lab = {}
    for u, E in ev.items():
        for k, (ts, sl, c, r1, rowid, ours) in enumerate(E):
            if ts < T:
                eid = rowid or f'{u}_{k}'; fb.append(dict(user_id=u, timestamp=ts, displayed_items=list(sl), clicked_item=c, event_id=eid))
                if ours: own[eid] = ours
            elif r1:
                xp.append((rowid, u, ts))
                if c is not None: lab[rowid] = (set(sl), c, u, ours)
    return fb, own, xp, lab, cv


POLS = [('greedy', dict(policy='greedy')), ('frozen', dict(policy='greedy', update=False)),
        ('greedy_d10', dict(policy='greedy', delta=0.10)), ('frozen_d10', dict(policy='greedy', delta=0.10, update=False)),
        ('greedy_cond', dict(policy='greedy', obj='cond')), ('frozen_cond', dict(policy='greedy', obj='cond', update=False)),
        ('greedy_cond_d10', dict(policy='greedy', obj='cond', delta=0.10)), ('frozen_cond_d10', dict(policy='greedy', obj='cond', delta=0.10, update=False)),
        ('const', dict(policy='const')), ('best', dict(policy='best'))]

if __name__ == '__main__':
    Td = float(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    tag = sys.argv[3] if len(sys.argv) > 3 else ''
    fb, own, xp, lab, cv = load(Td)
    res = {}; t0 = time.time()
    res['mode2'] = mode4.pick(fb, cv, xp, mode='shipped', own_prev=own)
    res['mode4'] = mode4.pick(fb, cv, xp, mode='model', own_prev=own, verbose=True)
    d4 = mode4.pick.last; d4 = d4.assign(cls=np.where(d4.nclk > 0, 'past', np.where(d4.never == 1, 'never', 'shown')))
    p4 = {(r, i): (p, c) for r, i, p, c in zip(d4.rowid, d4.item, d4.p, d4.cls)}
    print('mode4 sec %.1f' % (time.time() - t0)); t0 = time.time()
    ev = rollout._events(fb, own); M, states = rollout.fit(ev, verbose=True)
    print('fit sec %.1f' % (time.time() - t0)); t0 = time.time()
    sim = rollout.Sim(M, states, cv, xp, N=N)
    print('sim build sec %.1f' % (time.time() - t0), 'Un', sim.Un, 'S', sim.S, 'K', sim.K)
    pR = {}
    for name, kw in POLS:
        t0 = time.time(); ch, dg = rollout.policy(sim, **kw); res[name] = sim.to_items(ch)
        if name == 'greedy':
            sc = dg['cond']
            for i in range(sim.Un):
                for s in range(sim.S):
                    if sim.act[i, s]:
                        for k, it in enumerate(sim.uni[i]):
                            if sc[i, s, k] >= 0: pR[(sim.rowid[i, s], it)] = float(sc[i, s, k])
        print(name, 'sec %.1f' % (time.time() - t0), 'rows', len(res[name]), flush=True)
    pickle.dump(dict(res=res, lab=lab, p4=p4, pR=pR), open(f'picks{tag}_T{Td}.pkl', 'wb'))
