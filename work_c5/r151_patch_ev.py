p = 'tools/loop/mg_r101_f24pp_ev.py'; s = open(p, encoding='utf-8').read()
rep = [
("cache = f'{OUTD}/joint_ev_b{B:g}.npz'",
 "JBUA = float(os.environ.get('JBUA', 0))   # R151: per-user beta inside the joint MAP fit (z of log1p(events + warm-up keys), this side)\n"
 "_zj = np.log1p((nev + _nw).numpy()); _zj = (_zj - _zj.mean()) / _zj.std(); Bj = torch.from_numpy((B * np.exp(JBUA * _zj)).astype(np.float32))\n"
 "cache = f'{OUTD}/joint_ev_b{B:g}' + (f'_jbua{JBUA:g}' if JBUA else '') + '.npz'"),
("    Lu = B ** 2 * (0.5 * nev + 1e-3); Li", "    Lu = Bj ** 2 * (0.5 * nev + 1e-3); Li"),
("        z = B * torch.einsum('ed,ekd->ek', U[eu], V[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1); return",
 "        z = Bj[eu][:, None] * torch.einsum('ed,ekd->ek', U[eu], V[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C)], 1), 1); return"),
("g = B * torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + B * torch.zeros(NU, 8).index_add_(0, wu, Vc[wi])",
 "g = Bj[:, None] * (torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + torch.zeros(NU, 8).index_add_(0, wu, Vc[wi]))"),
("g = B * torch.zeros(NI, 8).index_add_(0, Cf, (r[:, :, None] * Uc[eu][:, None, :]).reshape(-1, 8)) + B * torch.zeros(NI, 8).index_add_(0, wi, Uc[wu])",
 "g = torch.zeros(NI, 8).index_add_(0, Cf, (r[:, :, None] * (Bj[eu][:, None] * Uc[eu])[:, None, :]).reshape(-1, 8)) + torch.zeros(NI, 8).index_add_(0, wi, Bj[wu][:, None] * Uc[wu])"),
]
for a, b in rep:
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
s = s.replace("(f'_bua{BUA:g}' if BUA else '') + (f'_{BUZ}'", "(f'_bua{BUA:g}' if BUA else '') + (f'_jbua{JBUA:g}' if JBUA else '') + (f'_{BUZ}'")
open(p, 'w', encoding='utf-8').write(s); print('ok')
