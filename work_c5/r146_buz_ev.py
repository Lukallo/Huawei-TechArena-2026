p = 'tools/loop/mg_r101_f24pp_ev.py'; s = open(p, encoding='utf-8').read()
a = "_ze = np.log1p((nev + torch.bincount(wu, minlength=NU).float()).numpy());"
assert s.count(a) == 1
s = s.replace(a, "BUZ = os.environ.get('BUZ', 'all'); _nw = torch.bincount(wu, minlength=NU).float()\n"
  "_ze = np.log1p({'all': nev + _nw, 'ev': nev, 'warm': _nw, 'clk': torch.zeros(NU).index_add_(0, eu, Ye.sum(1)) + _nw}[BUZ].numpy());")
s = s.replace("(f'_bua{BUA:g}' if BUA else '')", "(f'_bua{BUA:g}' if BUA else '') + (f'_{BUZ}' if BUZ != 'all' else '')")
open(p, 'w', encoding='utf-8').write(s); print('ok')
