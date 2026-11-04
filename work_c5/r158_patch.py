p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "BUS = float(os.environ.get('BUS', 0))"
s = s.replace(a, "BUAP = os.environ.get('BUAP'); Bp = torch.from_numpy((B * np.exp(float(BUAP) * _ze)).astype(np.float32)) if BUAP else Bu; " + a, 1)
a = "            zz = (Bu[torch.from_numpy(uu)][:, None] * torch.from_numpy(Ms[uu]))[:, :, None] * torch.einsum('nkd,nid->nki', S, Vv[a:b_])"
assert s.count(a) == 1
s = s.replace(a, a.replace("Bu[torch.from_numpy(uu)]", "Bp[torch.from_numpy(uu)]"))
s = s.replace("(f'_aget{AGET:g}' if AGET else '')", "(f'_aget{AGET:g}' if AGET else '') + (f'_buap{BUAP}' if BUAP else '')")
open(p, 'w', encoding='utf-8').write(s); print('ok')
