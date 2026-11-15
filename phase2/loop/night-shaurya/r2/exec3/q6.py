"""Q6: missdecay warm_m 0.15 (primary) / 0.2 (secondary) vs round-3 config (m 0.1). See PREREG.md."""
import sys, zlib, numpy as np, pandas as pd
sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import score_warm as sw
pd.set_option('display.width', 250)

def make(m, d=0.1, shuffle=False):
    def pick(h, ts, valid):
        cand = [(it, c, s, since, lj) for it, (c, s, since, lt, lj) in h.stats.items() if c > 0 and valid(it, ts)]
        if not cand: return None
        miss = [s - c for _, c, s, _, _ in cand]
        if shuffle:
            rng = np.random.default_rng(zlib.crc32(f"{id(h)}|{ts}".encode()) if False else zlib.crc32(f"{h.events[0][0]}|{len(h.events)}|{ts}".encode()))
            miss = list(rng.permutation(miss))
        best, bs = None, None
        for (it, c, s, since, lj), ms in zip(cand, miss):
            num = c - m * ms
            sc = (num / (1.0 + d * since) if num > 0 else num, lj)   # tie -> most recent click (largest event index)
            if bs is None or sc > bs: best, bs = it, sc
        return best
    return pick

cols = ['rows', 'differ', 'onslate', 'onslate_ref', 'LB', 'LB_ref', 'dLB', 'seLB', 'z', 'h2h_n', 'h2h_d', 'se_h2h']
for name, fn in [('repro m0.10', make(0.1)), ('PRIMARY m0.15', make(0.15)), ('secondary m0.20', make(0.2)),
                 ('CONTROL m0.15 shuffled-miss', make(0.15, shuffle=True))]:
    print(f'== {name}'); print(sw.score(fn)[cols].to_string(), flush=True)
for name, fn in [('m0.10', make(0.1)), ('m0.15', make(0.15)), ('m0.20', make(0.2))]:
    print('total_realised', name, {k: round(v, 3) for k, v in sw.total_realised(fn).items()}, flush=True)
import emu_r0
w, r = emu_r0.run(4.0, {'mostclicked': sw.mostclicked, 'm0.10': make(0.1), 'm0.15': make(0.15), 'm0.20': make(0.2)})
print('EMU T=4 (ref = missdecay m0.1)'); print(r[cols].to_string())
print('DONE')
