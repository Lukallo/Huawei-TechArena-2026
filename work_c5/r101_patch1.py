p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "rt = (_k + 5 * r0) / (_n + 5); c_hat = C + (np.log(rt / (1 - rt)) - np.log(r0 / (1 - r0)))"
assert s.count(a) == 1
s = s.replace(a, a + """
# R101 (b) per-user c_u uncertainty: Fisher I_u = sum over pre-C4 events of p_e (1 - p_e), p_e = event has-click prob at the MAP
_z = B * torch.einsum('ed,ekd->ek', torch.from_numpy(mu_np.astype(np.float32))[eu], V[Ce]); _pa = 1 - torch.sigmoid(C - torch.logsumexp(_z, 1))
I_u = torch.zeros(NU).index_add_(0, eu, _pa * (1 - _pa)).numpy(); del _z, _pa
cu_sd_u = 1.0 / np.sqrt(I_u + 1.0 / 0.6 ** 2)        # prior sd 0.6 (= the between-user no-click spread) when a user has no events""")
a = "        cs = torch.from_numpy((np.repeat(c_hat[a:b_, None], K, 1) + cu_sd * rng.standard_normal((b_ - a, K))).astype(np.float32)) if cu_sd > 0 else torch.full((b_ - a, K), C)"
assert s.count(a) == 1
s = s.replace(a, """        sd_ = cu_sd_u[a:b_, None] if (isinstance(cu_sd, str) and cu_sd == 'I') else cu_sd
        cs = torch.from_numpy((np.repeat(c_hat[a:b_, None], K, 1) + sd_ * rng.standard_normal((b_ - a, K))).astype(np.float32)) if (isinstance(cu_sd, str) or cu_sd > 0) else torch.full((b_ - a, K), C)""")
a = "    elif a.startswith('cu'): cols[a] = std(np.log(predictive(cu_sd=float(a[2:])) + 1e-12))"
assert s.count(a) == 1
s = s.replace(a, "    elif a == 'cuI': cols[a] = std(np.log(predictive(cu_sd='I') + 1e-12))\n" + a)
open(p, 'w', encoding='utf-8').write(s); print('ok')
