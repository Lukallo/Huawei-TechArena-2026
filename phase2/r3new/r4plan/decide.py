"""usage: decide.py OUTDIR  (reads OUTDIR/cut{1,2,3}.txt from r3labels with OURS=L1, and OUTDIR/extra.txt)"""
import sys, re, os
o = sys.argv[1]
pat = re.compile(r'^\s+OURS - (\w+): (-?[\d.]+) \(([\d.]+)\) \[(-?[\d.]+) (-?[\d.]+)\] n=(\d+)')
res = {}
for c in (1, 2, 3):
    f = os.path.join(o, f'cut{c}.txt')
    if not os.path.exists(f): continue
    for line in open(f):
        m = pat.match(line)
        if m:
            k, v, se, a, b, n = m.groups(); v, se, a, b = -float(v), float(se), -float(a), -float(b)   # sign: CAND - L1
            res.setdefault(k, []).append((c, v, se, a, b, int(n)))
print('CAND - L1 head-to-head (both on slate, differ), per cut day:  value SE [halves] n  -> z')
win = {}
for k, rows in res.items():
    print(f'  {k:5s} ' + ' | '.join(f'd{c}: {v:+.3f} ({se:.3f}) [{a:+.3f} {b:+.3f}] n{n} z{v / max(se, 1e-9):+.1f}' for c, v, se, a, b, n in rows))
    good = [r for r in rows if r[1] >= 2 * r[2] and r[3] > 0 and r[4] > 0 and r[5] >= 300]
    bad = [r for r in rows if r[1] <= -1 * r[2]]
    win[k] = (len(good), len(bad), len(rows))
print('\nRULE: switch from L1 to CAND only if >= 2 of the cuts give z >= 2, both halves > 0, n >= 300, and no cut z <= -1.')
ok = [k for k, (g, b, n) in win.items() if g >= 2 and b == 0]
pref = [k for k in ('MDE', 'MD', 'MDS', 'MC', 'L1B') if k in ok]
print('ELIGIBLE:', ok or 'none', '-> WARM CHOICE:', pref[0] if pref else 'L1 (keep last pick)')
