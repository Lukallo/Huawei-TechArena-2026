p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "        lle = (Ye[e0:e1][:, None, :] * zz).sum(2) + (Ye[e0:e1].sum(1) == 0).float()[:, None] * cs[lu] - l\n"
assert s.count(a) == 1
s = s.replace(a, a + "        if WANY != 1:   # R138: weight the has-click part log P(any|u) / log P(none|u); which-item part kept at 1\n"
    "            hz = (Ye[e0:e1].sum(1) > 0).float()[:, None]; li = torch.logsumexp(zz, 2)\n"
    "            lle = hz * ((Ye[e0:e1][:, None, :] * zz).sum(2) - li) + WANY * (hz * (li - l) + (1 - hz) * (cs[lu] - l))\n")
a = "TAU = float(os.environ.get('TAU', 0))"
s = s.replace(a, "WANY = float(os.environ.get('WANY', 1)); " + a, 1)
s = s.replace("os.environ.get('TAG', '')", "(f'_wany{WANY:g}' if WANY != 1 else '') + os.environ.get('TAG', '')")
open(p, 'w', encoding='utf-8').write(s); print('ok')
