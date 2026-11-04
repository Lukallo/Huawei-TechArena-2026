p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
rep = [
("cache = f'{OUTD}/joint_b{B:g}' + (f'_jlw{JLW:g}' if JLW != 1 else '') + '.npz'",
 "JBUA = float(os.environ.get('JBUA', 0))   # R151: per-user beta inside the joint MAP fit (same evidence z as BUA)\n"
 "_zj = np.log1p((nev + nwarm).numpy()); _zj = (_zj - _zj.mean()) / _zj.std(); Bj = torch.from_numpy((B * np.exp(JBUA * _zj)).astype(np.float32))\n"
 "cache = f'{OUTD}/joint_b{B:g}' + (f'_jlw{JLW:g}' if JLW != 1 else '') + (f'_jbua{JBUA:g}' if JBUA else '') + '.npz'"),
("    Lu = B ** 2 * (0.5 * nev + 1e-3); Li", "    Lu = Bj ** 2 * (0.5 * nev + 1e-3); Li"),
("        z = B * torch.einsum('ed,ekd->ek', U[eu], V[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1)\n        return",
 "        z = Bj[eu][:, None] * torch.einsum('ed,ekd->ek', U[eu], V[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1)\n        return"),
("g = B * torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + LWARM_J * B * torch.zeros(NU, 8).index_add_(0, wu, Vc[wi])",
 "g = Bj[:, None] * (torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + LWARM_J * torch.zeros(NU, 8).index_add_(0, wu, Vc[wi]))"),
("g = B * torch.zeros(NI, 8).index_add_(0, Cf, (r[:, :, None] * Uc[eu][:, None, :]).reshape(-1, 8)) + LWARM_J * B * torch.zeros(NI, 8).index_add_(0, wi, Uc[wu])",
 "g = torch.zeros(NI, 8).index_add_(0, Cf, (r[:, :, None] * (Bj[eu][:, None] * Uc[eu])[:, None, :]).reshape(-1, 8)) + LWARM_J * torch.zeros(NI, 8).index_add_(0, wi, Bj[wu][:, None] * Uc[wu])"),
]
for a, b in rep:
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
s = s.replace("(f'_cua{CUA:g}' if CUA else '')", "(f'_cua{CUA:g}' if CUA else '') + (f'_jbua{JBUA:g}' if JBUA else '')")
open(p, 'w', encoding='utf-8').write(s); print('ok')
