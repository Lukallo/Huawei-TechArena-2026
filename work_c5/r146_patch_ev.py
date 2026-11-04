p = 'tools/loop/mg_r101_f24pp_ev.py'; s = open(p, encoding='utf-8').read()
a = "nev = torch.bincount(eu, minlength=NU).float(); nimp = torch.bincount(Cf, minlength=NI).float()\n"
assert s.count(a) == 1
s = s.replace(a, a + "BUA = float(os.environ.get('BUA', 0))   # R146: beta_u = B * exp(BUA * z(log1p(events + warm-up keys))), z within this side (as val)\n"
  "_ze = np.log1p((nev + torch.bincount(wu, minlength=NU).float()).numpy()); _ze = (_ze - _ze.mean()) / _ze.std(); Bu = torch.from_numpy((B * np.exp(BUA * _ze)).astype(np.float32))\n")
r = [("    zz = B * torch.einsum('ekd,eid->eki', S[lu], V[Ce[e0:e1]]);", "    zz = Bu[a:b_][lu][:, None, None] * torch.einsum('ekd,eid->eki', S[lu], V[Ce[e0:e1]]);"),
     ("index_add_(0, lu, lle) + B * torch.einsum('nkd,nd->nk', S, Sw[a:b_])", "index_add_(0, lu, lle) + Bu[a:b_][:, None] * torch.einsum('nkd,nd->nk', S, Sw[a:b_])"),
     ("w = torch.softmax(lw, 1); zz = B * torch.einsum('nkd,nid->nki', S, V[it_e[a:b_]])", "w = torch.softmax(lw, 1); zz = Bu[torch.from_numpy(uu)][:, None, None] * torch.einsum('nkd,nid->nki', S, V[it_e[a:b_]])"),
     ("tag = f'b{B:g}' + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '')", "tag = f'b{B:g}' + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '') + (f'_bua{BUA:g}' if BUA else '')"),
     ("'.npz', pbar=ev_pbar", "(f'_bua{BUA:g}' if BUA else '') + '.npz', pbar=ev_pbar")]
for x, y_ in r:
    assert s.count(x) == 1, x; s = s.replace(x, y_)
open(p, 'w', encoding='utf-8').write(s); print('ok')
