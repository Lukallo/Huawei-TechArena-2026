"""H3b controls: is lam=0.1/out=0.2 just a steeper missdecay m? (a) missdecay m=0.15/0.2; (b) H3b with missdecay's
own 'since' (all misses) instead of Ls; (c) out=0.25/0.3 neighbours. SELECT only. -> probe3_out.txt"""
import sys, os
sys.argv = [sys.argv[0], 'none']
import probe as p, score_warm as sw
p.fo = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe3_out.txt'), 'w')
def h3s(lam, out, d=0.1):
    def fn(h, ts, valid):
        f = p.feats(h); best, bs = None, None
        for it, (c, s, since, lt, lj) in h.stats.items():
            if c <= 0 or not valid(it, ts): continue
            l = f['L'].get(it, 0)
            num = c - lam * l - out * (s - c - l)
            sc = (num / (1.0 + d * since) if num > 0 else num, lj)
            if bs is None or sc > bs: best, bs = it, sc
        return best
    return fn
for m in [0.15, 0.2]:
    p.run(f'missdecay m={m}', lambda h, t, v, m=m: sw.missdecay(h, t, v, m=m))
p.run('H3b lam=0.1 out=0.2 since=all', h3s(0.1, 0.2))
for out in [0.25, 0.3]:
    p.run(f'H3b lam=0.1 out={out} d=0.1(Ls)', p.h3(0.1, 0.1, out))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe3_out.txt.done'), 'w').write('done\n')
