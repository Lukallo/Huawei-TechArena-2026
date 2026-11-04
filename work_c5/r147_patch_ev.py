p = 'tools/loop/mg_r101_f24pp_ev.py'; s = open(p, encoding='utf-8').read()
a = "    lle = (Ye[e0:e1][:, None, :] * zz).sum(2) + (Ye[e0:e1].sum(1) == 0).float()[:, None] * CP - l\n"
assert s.count(a) == 1
s = s.replace(a, a + "    if WANY != 1:   # has-click part weighted WANY (as the val side)\n"
  "        hz = (Ye[e0:e1].sum(1) > 0).float()[:, None]; li = torch.logsumexp(zz, 2)\n"
  "        lle = hz * ((Ye[e0:e1][:, None, :] * zz).sum(2) - li) + WANY * (hz * (li - l) + (1 - hz) * (CP - l))\n")
a = "BUA = float(os.environ.get('BUA', 0))"
s = s.replace(a, "WANY = float(os.environ.get('WANY', 1)); " + a, 1)
s = s.replace("(f'_bua{BUA:g}' if BUA else '')", "(f'_wany{WANY:g}' if WANY != 1 else '') + (f'_bua{BUA:g}' if BUA else '')")
open(p, 'w', encoding='utf-8').write(s); print('ok')
