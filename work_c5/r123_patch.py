p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "cache = f'{OUTD}/joint_b{B:g}.npz'"
assert s.count(a) == 1
s = s.replace(a, "JLW = float(os.environ.get('JLWARM', 1)); LWARM_J = JLW   # R123: warm-up likelihood weight inside the joint MAP fit\ncache = f'{OUTD}/joint_b{B:g}' + (f'_jlw{JLW:g}' if JLW != 1 else '') + '.npz'")
a = "B * torch.zeros(NU, 8).index_add_(0, wu, Vc[wi]); Xn = Yb + g / Lu[:, None]"
assert s.count(a) == 1
s = s.replace(a, "LWARM_J * B * torch.zeros(NU, 8).index_add_(0, wu, Vc[wi]); Xn = Yb + g / Lu[:, None]")
a = "B * torch.zeros(NI, 8).index_add_(0, wi, Uc[wu]); Xn = Yb + g / Li[:, None]"
assert s.count(a) == 1
s = s.replace(a, "LWARM_J * B * torch.zeros(NI, 8).index_add_(0, wi, Uc[wu]); Xn = Yb + g / Li[:, None]")
a = "    S0 = torch.zeros(NU, 8).index_add_(0, wu, V[wi]) + torch.zeros(NU, 8).index_add_(0, eu, (Ye[:, :, None] * V[Ce]).sum(1))"
assert s.count(a) == 1
s = s.replace(a, "    S0 = LWARM_J * torch.zeros(NU, 8).index_add_(0, wu, V[wi]) + torch.zeros(NU, 8).index_add_(0, eu, (Ye[:, :, None] * V[Ce]).sum(1))")
s = s.replace("+ ('_itempp' if ITEMPP else '') + '_va.npy'", "+ ('_itempp' if ITEMPP else '') + (f'_jlw{JLW:g}' if JLW != 1 else '') + '_va.npy'")
s = s.replace("+ (f'_lw{LWARM:g}' if LWARM != 1 else '') + '_p.npy'", "+ (f'_lw{LWARM:g}' if LWARM != 1 else '') + (f'_jlw{JLW:g}' if JLW != 1 else '') + '_p.npy'")
open(p, 'w', encoding='utf-8').write(s); print('ok')
