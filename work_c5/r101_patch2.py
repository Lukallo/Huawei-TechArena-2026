p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "eoff = np.searchsorted(eu_np, np.arange(NU + 1))"
assert s.count(a) == 1
s = s.replace(a, a + """
CP = float(os.environ.get('CPOST', C))                 # (c) outside constant used in the posterior + predictive (V, U fixed)
TAU = float(os.environ.get('TAU', 0))                 # (d) delay tempering: ll x exp(-delay_u / TAU h) (power posterior)
_last = np.full(NU, -1, np.int64); np.maximum.at(_last, eu_np, T['e_ts'][pe])
_vts = np.zeros(NU, np.int64); _vts[eu_v] = T['e_ts'][T['r_ev'][ri][::10]]
delay_h = np.where(_last >= 0, (_vts - _last) / 3600.0, 1e3); temp_u = np.exp(-delay_h / TAU) if TAU > 0 else np.ones(NU)""")
s = s.replace("torch.full((b_ - a, K), C)", "torch.full((b_ - a, K), CP)")
a = "        if prior_k0 > 0: ll = ll"
assert s.count(a) == 1
s = s.replace(a, "        if TAU > 0: ll = ll * torch.from_numpy(temp_u[a:b_].astype(np.float32))[:, None]\n" + a)
s = s.replace("np.save(f'{OUTD}/r101_{a}_b{B:g}_va.npy'", "np.save(f'{OUTD}/r101_{a}_b{B:g}' + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '') + '_va.npy'")
open(p, 'w', encoding='utf-8').write(s); print('ok')
