"""Emulated round 2 (bestresp/emu.py scope): history = pre-round + round-1 pooled events before R1 day T
(from r2in/feedback_long, which is exactly that), test = clicked round-1 events at >= T whose user has >= 1 valid past
click (validity from the round-1 catalogue). Scores mostclicked (anchor) and missdecay, paired, user bootstrap 1000.
Usage: python emu_r0.py [T ...]   (default 3 4)"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst')
import score_warm as sw

R0 = 1736380800
valid = sw.load_catalog('C:/ta/data/r1in/catalog.csv')
ALL = sw.load_events('C:/ta/data/r2in/feedback_long.parquet')


def run(Td, pick_fns, B=1000):
    T = R0 + int(Td * sw.DAY)
    H = sw.build_hist({u: [e for e in E if e[0] < T] for u, E in ALL.items()})
    rows = [(u, ts, frozenset(it), c) for u, E in ALL.items() for (ts, it, c) in E if T <= ts < R0 + 5 * sw.DAY and c is not None]
    df = pd.DataFrame(rows, columns=['user_id', 'timestamp', 'slate', 'ci'])
    df['ref'] = [sw.missdecay(H[u], t, valid) if u in H else None for u, t in zip(df.user_id, df.timestamp)]
    df['ship'] = [sw.mostclicked(H[u], t, valid) if u in H else None for u, t in zip(df.user_id, df.timestamp)]
    w = df[df.ship.notna()].reset_index(drop=True)
    out = {}
    for name, fn in pick_fns.items():
        pk = [fn(H[u], t, valid) for u, t in zip(w.user_id, w.timestamp)]
        out[name] = sw.compare(w, pk, B)
    return w, pd.DataFrame(out).T.round(3)


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    for Td in [float(a) for a in sys.argv[1:]] or [3.0, 4.0]:
        w, r = run(Td, {'mostclicked': sw.mostclicked, 'missdecay': sw.missdecay})
        print(f'T={Td}: test rows {len(w)} (ref = missdecay; dLB = row - missdecay)')
        print(r.to_string())
