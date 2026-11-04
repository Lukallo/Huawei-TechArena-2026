p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000"
assert s.count(a) == 1
s = s.replace(a, "T0, DAY = 1737331200, 86400; C4 = T0 + int(os.environ.get('CUTDAY', 4)) * DAY; NU, NI = 54456, 50000   # CUTDAY: R152 fresh-split support (cut = T0 + CUTDAY days)")
a = "PZ = np.load(os.environ.get('POOL', 'C:/Users/luka/magpie_pool/pool_r6_rg.npz')); ri = PZ['va_rowidx']; y = PZ['y_va'].astype(int); N = len(y)"
assert s.count(a) == 1
s = s.replace(a, "if os.environ.get('ROWS'):   # R152: any slate-contiguous train row set (10 rows per event, events at/after the cut)\n"
  "    ri = np.load(os.environ['ROWS']).astype(np.int64); y = T['r_click'][ri].astype(int); N = len(y)\n"
  "    assert N % 10 == 0 and (T['r_ev'][ri].reshape(-1, 10) == T['r_ev'][ri][::10][:, None]).all() and (T['e_ts'][T['r_ev'][ri]] >= C4).all()\n"
  "else:\n    " + a)
open(p, 'w', encoding='utf-8').write(s); print('ok')
