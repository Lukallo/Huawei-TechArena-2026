p = 'work_c5/r110_icpt.py'; s = open(p, encoding='utf-8').read()
a = "    m = (n >= lo) & (n <= hi); print(f'   items shown {lo}-{hi}: {m.sum():6d}  sd(b) {bb[m].std():.4f}  mean {bb[m].mean():+.4f}')"
assert s.count(a) == 1
s = s.replace(a, "    m = (n >= lo) & (n <= hi)\n    if m.sum() == 0: continue\n    nv = (1.0 / hh[m]).mean(); ex = bb[m].var() - nv\n    print(f'   items shown {lo}-{hi}: {m.sum():6d}  sd(b) {bb[m].std():.4f}  noise var {nv:.4f}  EXCESS var {ex:+.4f} (sd {np.sqrt(max(ex, 0)):.3f})')")
a = "bb = b.detach().numpy(); n = nshow.numpy()"
s = s.replace(a, a + "; hh = h.numpy()")
open(p, 'w', encoding='utf-8').write(s); print('ok')
