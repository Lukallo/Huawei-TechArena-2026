p = 'tools/loop/mg_c4_oracle.py'; s = open(p, encoding='utf-8').read()
a = "res = [_varm(a) if a.startswith('V=') else _warm(a) if a.startswith('W=') else _sarm(a) if a.startswith('S=') else ARMS[a]() for a in sel]"
assert a in s
b = """def _parm(a):   # R23: P=<npz> posterior-predictive mean taste term over samples (single taste column t_s)
    z = np.load(a[2:]); Us, Vs = z['U'], z['V']
    ts = np.mean([np.einsum('nd,nd->n', Us[k][vu].astype(np.float32), Vs[k][vi].astype(np.float32)) for k in range(len(Us))], 0).astype(F32)
    return run(f'P:{len(Us)} posterior samples', {'t_s': ts}, EXPO_EST, CU_EST)
def _qarm(a):   # matched control: single t_s column from a vector file with Rocchio users
    Vq = unit(np.load(a[2:]).astype(np.float64)).astype(F32); Uq = unit(user_sum(Lu, Li, Vq)).astype(F32)
    return run('Q:' + os.path.basename(a[2:])[:-4] + ' t_s only', taste_feats(Vq, Uq), EXPO_EST, CU_EST)
res = [_varm(a) if a.startswith('V=') else _warm(a) if a.startswith('W=') else _sarm(a) if a.startswith('S=') else _parm(a) if a.startswith('P=') else _qarm(a) if a.startswith('Q=') else ARMS[a]() for a in sel]"""
open(p, 'w', encoding='utf-8').write(s.replace(a, b)); print('ok')
