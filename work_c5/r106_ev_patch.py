p = 'tools/loop/mg_r101_f24pp_ev.py'; s = open(p, encoding='utf-8').read()
a = "pred = np.zeros((Ev, 10))"
assert s.count(a) == 1
s = s.replace(a, a + "\nev_pbar = np.zeros(Ev); ev_plug = np.zeros(Ev); ev_var = np.zeros(Ev)   # R106 per-eval-event posterior stats of P(any)")
a = "    pred[a:b_] = (w[:, :, None] * torch.exp(zz - l[:, :, None])).sum(1).numpy()"
assert s.count(a) == 1
s = s.replace(a, a + """
    pany = torch.exp(zz - l[:, :, None]).sum(2); pb = (w * pany).sum(1); ev_pbar[a:b_] = pb.numpy(); ev_var[a:b_] = (w * (pany - pb[:, None]) ** 2).sum(1).numpy()
    ub = (w[:, :, None] * S).sum(1); ub = ub / ub.norm(dim=1, keepdim=True).clamp(min=1e-9)
    z1 = B * torch.einsum('nd,nid->ni', ub, V[it_e[a:b_]]); l1 = torch.logsumexp(torch.cat([z1, torch.full((len(z1), 1), CP)], 1), 1)
    ev_plug[a:b_] = torch.exp(z1 - l1[:, None]).sum(1).numpy()""")
a = "lp = np.empty(len(E['r_ev'])); lp[oe] = np.log(pred.ravel() + 1e-12)          # back to eval.npz row order"
assert s.count(a) == 1
s = s.replace(a, a + "\nnp.savez(f\"{OUTD}/r106_evstats_ev\" + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '') + '.npz', pbar=ev_pbar, plug=ev_plug, var=ev_var)   # per eval EVENT (event index)")
open(p, 'w', encoding='utf-8').write(s); print('ok')
