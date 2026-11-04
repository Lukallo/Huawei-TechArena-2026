p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "else torch.full((b_ - a, K), CP)"
assert s.count(a) == 1
s = s.replace(a, "else (torch.full((b_ - a, K), CP) + torch.from_numpy((CUA * _ze[a:b_]).astype(np.float32))[:, None])")
a = "BUS = float(os.environ.get('BUS', 0))"
s = s.replace(a, "CUA = float(os.environ.get('CUA', 0)); " + a, 1)   # R150: outside constant c_u = CP + CUA * z_u (evidence z)
s = s.replace("(f'_bia{BIA:g}' if BIA else '')", "(f'_bia{BIA:g}' if BIA else '') + (f'_cua{CUA:g}' if CUA else '')")
open(p, 'w', encoding='utf-8').write(s); print('ok')
