p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "eoff = np.searchsorted(eu_np, np.arange(NU + 1))"
assert s.count(a) == 1
s = s.replace(a, a + "\nBUA = float(os.environ.get('BUA', 0))   # R146: per-user beta_u = B * exp(BUA * z(log1p nobs)) in the IS posterior + predictive\n"
  "_ze = np.log1p(nobs); _ze = (_ze - _ze.mean()) / _ze.std(); Bu = torch.from_numpy((B * np.exp(BUA * _ze)).astype(np.float32))")
a = "        zz = B * torch.einsum('ekd,eid->eki', S[lu], V[Ce[e0:e1]])"
assert s.count(a) == 1
s = s.replace(a, "        zz = Bu[a:b_][lu][:, None, None] * torch.einsum('ekd,eid->eki', S[lu], V[Ce[e0:e1]])")
a = "LWARM * B * torch.einsum('nkd,nd->nk', S, Sw[a:b_])"
assert s.count(a) == 1
s = s.replace(a, "LWARM * Bu[a:b_][:, None] * torch.einsum('nkd,nd->nk', S, Sw[a:b_])")
a = "            zz = B * torch.einsum('nkd,nid->nki', S, Vv[a:b_])"
assert s.count(a) == 1
s = s.replace(a, "            zz = Bu[torch.from_numpy(uu)][:, None, None] * torch.einsum('nkd,nid->nki', S, Vv[a:b_])")
s = s.replace("(f'_wany{WANY:g}' if WANY != 1 else '') + os.environ.get('TAG', '')", "(f'_wany{WANY:g}' if WANY != 1 else '') + (f'_bua{BUA:g}' if BUA else '') + os.environ.get('TAG', '')")
open(p, 'w', encoding='utf-8').write(s); print('ok')
