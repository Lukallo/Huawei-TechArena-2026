p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "Bu = torch.from_numpy((B * np.exp(BUA * _ze)).astype(np.float32))"
assert s.count(a) == 1
s = s.replace(a, a + "\nBUS = float(os.environ.get('BUS', 0))   # R148: per-sample beta multiplier exp(BUS * N(0,1)) per (user, IS draw): beta_u learned by the posterior")
# posterior: per-sample multiplier Mk (b_-a, K)
a = "        zz = Bu[a:b_][lu][:, None, None] * torch.einsum('ekd,eid->eki', S[lu], V[Ce[e0:e1]])"
assert s.count(a) == 1
s = s.replace(a, "        Mk = torch.from_numpy(np.exp(BUS * rng.standard_normal((b_ - a, K))).astype(np.float32)) if BUS > 0 else torch.ones(b_ - a, K)\n"
  "        zz = (Bu[a:b_][lu][:, None] * Mk[lu])[:, :, None] * torch.einsum('ekd,eid->eki', S[lu], V[Ce[e0:e1]])")
a = "LWARM * Bu[a:b_][:, None] * torch.einsum('nkd,nd->nk', S, Sw[a:b_])"
assert s.count(a) == 1
s = s.replace(a, "LWARM * Bu[a:b_][:, None] * Mk * torch.einsum('nkd,nd->nk', S, Sw[a:b_])")
a = "        Us[a:b_] = S.numpy(); Wl[a:b_] = w.numpy(); Cs[a:b_] = cs.numpy()"
assert s.count(a) == 1
s = s.replace(a, a + "; Ms[a:b_] = Mk.numpy()")
a = "    Us = np.zeros((NU, K, 8), np.float32); Wl = np.zeros((NU, K), np.float32); Cs = np.zeros((NU, K), np.float32)"
assert s.count(a) == 1
s = s.replace(a, a + "; Ms = np.ones((NU, K), np.float32)")
a = "            zz = Bu[torch.from_numpy(uu)][:, None, None] * torch.einsum('nkd,nid->nki', S, Vv[a:b_])"
assert s.count(a) == 1
s = s.replace(a, "            zz = (Bu[torch.from_numpy(uu)][:, None] * torch.from_numpy(Ms[uu]))[:, :, None] * torch.einsum('nkd,nid->nki', S, Vv[a:b_])")
s = s.replace("(f'_bua{BUA:g}' if BUA else '') + (f'_{BUZ}'", "(f'_bua{BUA:g}' if BUA else '') + (f'_bus{BUS:g}' if BUS else '') + (f'_{BUZ}'")
open(p, 'w', encoding='utf-8').write(s); print('ok')
