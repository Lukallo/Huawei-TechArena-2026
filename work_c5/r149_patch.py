p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9)\n"
assert s.count(a) == 1
s = s.replace(a, a + "BIA = float(os.environ.get('BIA', 0))   # R149: per-item taste sharpness exp(BIA * z(log1p impressions < cut)) on V (IS + predictive only)\n"
  "if BIA:\n    _zi = np.log1p(nimp.numpy()); _zi = (_zi - _zi.mean()) / _zi.std(); V = V * torch.from_numpy(np.exp(BIA * _zi).astype(np.float32))[:, None]\n")
s = s.replace("(f'_bus{BUS:g}' if BUS else '')", "(f'_bus{BUS:g}' if BUS else '') + (f'_bia{BIA:g}' if BIA else '')")
open(p, 'w', encoding='utf-8').write(s); print('ok')
