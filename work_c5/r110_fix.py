p = 'work_c5/r110_icpt.py'; s = open(p, encoding='utf-8').read()
a = s[s.index("b = torch.zeros(NI, requires_grad=True)"):s.index("bb = b.detach().numpy(); n = nshow.numpy()")]
new = """b = torch.zeros(NI); nshow = torch.bincount(Ce.reshape(-1), minlength=NI).float(); Cf = Ce.reshape(-1)
for it in range(12):   # damped diagonal Newton on the per-item intercepts, recentred (sum 0) each step
    z = S + b[Ce]; zz = torch.cat([z, torch.full((len(z), 1), C)], 1); p = torch.softmax(zz, 1)[:, :10]
    g = torch.zeros(NI).index_add_(0, Cf, (Ye - p).reshape(-1)) - L2 * b
    h = torch.zeros(NI).index_add_(0, Cf, (p * (1 - p)).reshape(-1)) + L2
    b = b + 0.8 * g / h; b = b - b[nshow > 0].mean() * (nshow > 0).float()
    if it in (0, 5, 11): print(f'  iter {it}: mean |grad| {float(g.abs().mean()):.3f}, sd(b) {float(b[nshow > 0].std()):.4f}', flush=True)
"""
s = s.replace(a, new); open(p, 'w', encoding='utf-8').write(s); print('ok')
