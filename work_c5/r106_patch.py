p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "    Vv = V[torch.from_numpy(ti.reshape(-1, 10))]; pred = np.zeros((len(eu_v), 10))"
assert s.count(a) == 1
s = s.replace(a, a + "\n    global EV_STATS; EV_STATS = dict(pbar=np.zeros(len(eu_v)), var=np.zeros(len(eu_v)), plug=np.zeros(len(eu_v)))")
a = "        pred[a:b_] = (w[:, :, None] * torch.exp(zz - l[:, :, None])).sum(1).numpy()"
assert s.count(a) == 1
s = s.replace(a, a + """
        # R106: per-event posterior stats of P(any click) = sum over the slate of p (outside option in the softmax)
        pany = torch.exp(zz - l[:, :, None]).sum(2); pb = (w * pany).sum(1)
        EV_STATS['pbar'][a:b_] = pb.numpy(); EV_STATS['var'][a:b_] = (w * (pany - pb[:, None]) ** 2).sum(1).numpy()
        ub = (w[:, :, None] * S).sum(1); ub = ub / ub.norm(dim=1, keepdim=True).clamp(min=1e-9)
        z1 = B * torch.einsum('nd,nid->ni', ub, Vv[a:b_]); l1 = torch.logsumexp(torch.cat([z1, cs.mean(1, keepdim=True)], 1), 1)
        EV_STATS['plug'][a:b_] = torch.exp(z1 - l1[:, None]).sum(1).numpy()""")
a = "    if a == 'f24':\n        _pr = predictive(); cols[a] = std(np.log(_pr + 1e-12))"
assert s.count(a) == 1
s = s.replace(a, a + "\n        np.savez(f'{OUTD}/r106_evstats' + (f'_c{CP:g}' if CP != C else '') + (f'_tau{TAU:g}' if TAU else '') + '.npz', **EV_STATS)")
open(p, 'w', encoding='utf-8').write(s); print('ok')
