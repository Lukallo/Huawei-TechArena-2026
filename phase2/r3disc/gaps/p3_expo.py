"""Probe 3a: (user,item) click rate vs exposure index; conditional on previous clicks; pre-round vs round-1 vs round-2."""
from feat import *
d = load(); R = d['R']; FB = d['FB']
ev2 = [(r.user_id, r.timestamp, r.items, r.clicked if isinstance(r.clicked, str) else None) for r in R.itertuples()]
ALL = sorted(FB + ev2, key=lambda e: e[1])
print('pre-round events', sum(e[1] < R1_0 for e in FB), 'slate size pre', np.mean([len(e[2]) for e in FB if e[1] < R1_0]), 'r1', np.mean([len(e[2]) for e in FB if e[1] >= R1_0]),
      'click rate pre', np.mean([isinstance(e[3], str) for e in FB if e[1] < R1_0]), 'r1', np.mean([isinstance(e[3], str) for e in FB if e[1] >= R1_0]), 'r2', np.mean([isinstance(e[3], str) for e in ev2]))
seen = collections.Counter(); clk = collections.Counter(); since = collections.Counter()
A = collections.defaultdict(lambda: [0, 0]); Bc = collections.defaultdict(lambda: [0, 0]); S = collections.defaultdict(lambda: [0, 0]); Cc = collections.defaultdict(lambda: [0, 0])
for u, ts, items, c in ALL:
    per = 'pre' if ts < R1_0 else ('r1' if ts < W0 else 'r2')
    hasc = isinstance(c, str)
    for it in items:
        k = (u, it); e = min(seen[k], 12); pc = min(clk[k], 5)
        y = int(it == c)
        A[(per, e)][0] += 1; A[(per, e)][1] += y                       # by exposure index, all slates
        if hasc: Cc[(per, e)][0] += 1; Cc[(per, e)][1] += y             # clicked slates only
        Bc[(per, pc, min(seen[k] - clk[k], 6))][0] += 1; Bc[(per, pc, min(seen[k] - clk[k], 6))][1] += y   # prior clicks x prior non-click exposures
        if clk[k] > 0: S[(per, min(clk[k], 3), min(since[k], 8))][0] += 1; S[(per, min(clk[k], 3), min(since[k], 8))][1] += y
    for it in items:
        k = (u, it); seen[k] += 1
        if it == c: clk[k] += 1; since[k] = 0
        else: since[k] += 1
for per in ['pre', 'r1', 'r2']:
    print(f'\n[{per}] click rate by exposure index e (prior exposures of this item to this user): all slates | clicked slates')
    print(' '.join(f'e{e}:{A[(per, e)][1] / max(A[(per, e)][0], 1) * 100:.1f}/{A[(per, e)][0]}' for e in range(13)))
    print(' '.join(f'e{e}:{Cc[(per, e)][1] / max(Cc[(per, e)][0], 1) * 100:.1f}' for e in range(13)))
    print(f'[{per}] rows = prior clicks 0..5+, cols = prior non-click exposures 0..6+ : click rate % (n)')
    for pc in range(6):
        print(pc, ' '.join(f'{Bc[(per, pc, s)][1] / max(Bc[(per, pc, s)][0], 1) * 100:5.1f}({Bc[(per, pc, s)][0]:>6})' for s in range(7)))
    print(f'[{per}] rows = prior clicks 1,2,3+, cols = exposures since last click 0..8+')
    for pc in range(1, 4):
        print(pc, ' '.join(f'{S[(per, pc, s)][1] / max(S[(per, pc, s)][0], 1) * 100:5.1f}({S[(per, pc, s)][0]:>6})' for s in range(9)))
