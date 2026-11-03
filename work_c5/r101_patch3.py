p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "        ll = torch.zeros(b_ - a, K).index_add_(0, lu, lle) + B * torch.einsum('nkd,nd->nk', S, Sw[a:b_])\n        if TAU > 0: ll = ll * torch.from_numpy(temp_u[a:b_].astype(np.float32))[:, None]"
assert s.count(a) == 1
b = """        ll = torch.zeros(b_ - a, K).index_add_(0, lu, lle) + LWARM * B * torch.einsum('nkd,nd->nk', S, Sw[a:b_])   # (2) warm-up weight
        if TAU > 0: ll = ll * torch.from_numpy(temp_u[a:b_].astype(np.float32))[:, None]
        if K0D > 0:   # (1) drift prior: + kappa0 * exp(-delay/TAUP) * u . u_MAP (log vMF, keeps the direction as the data fades)
            ll = ll + torch.from_numpy((K0D * np.exp(-delay_h[a:b_] / TAUP)).astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', S, mu[a:b_])"""
s = s.replace(a, b)
a = "TAU = float(os.environ.get('TAU', 0))"
s = s.replace(a, "LWARM = float(os.environ.get('LWARM', 1)); K0D = float(os.environ.get('K0D', 0)); TAUP = float(os.environ.get('TAUP', 48))\n" + a, 1)
a = "np.save(f'{OUTD}/r101_{a}_b{B:g}' + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '') + '_va.npy'"
assert s.count(a) == 1
s = s.replace(a, "np.save(f'{OUTD}/r101_{a}_b{B:g}' + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '') + (f'_k0d{K0D:g}_taup{TAUP:g}' if K0D else '') + (f'_lw{LWARM:g}' if LWARM != 1 else '') + '_va.npy'")
# keep the raw predictive of the last f24-type arm for the Brier / split diagnostics
a = "    if a == 'f24': cols[a] = std(np.log(predictive() + 1e-12))"
assert s.count(a) == 1
s = s.replace(a, "    if a == 'f24':\n        _pr = predictive(); cols[a] = std(np.log(_pr + 1e-12))\n        np.save(f'{OUTD}/r101_raw_' + (f'c{CP:g}' if CP != C else 'c3.5') + (f'_tau{TAU:g}' if TAU else '') + (f'_k0d{K0D:g}_taup{TAUP:g}' if K0D else '') + (f'_lw{LWARM:g}' if LWARM != 1 else '') + '_p.npy', _pr.astype(np.float32))")
open(p, 'w', encoding='utf-8').write(s); print('ok')
