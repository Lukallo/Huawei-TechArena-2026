p = 'tools/loop/mg_c4_oracle.py'; s = open(p, encoding='utf-8').read()
a = "res = [_varm(a) if a.startswith('V=') else _warm(a) if a.startswith('W=') else _sarm(a) if a.startswith('S=') else _parm(a) if a.startswith('P=') else _qarm(a) if a.startswith('Q=') else ARMS[a]() for a in sel]"
assert a in s
b = """def _rarm(a):   # R46: R=<vecfile>|<samples npz>: full point taste block of the vector file + the PP mean t_s column
    pv, ps = a[2:].split('|'); z = np.load(ps); Us, Vs = z['U'], z['V']
    ts = np.mean([np.einsum('nd,nd->n', Us[k][vu].astype(np.float32), Vs[k][vi].astype(np.float32)) for k in range(len(Us))], 0).astype(F32)
    return run('R:' + os.path.basename(pv)[:-4] + ' + PP', {**taste_feats(unit(np.load(pv).astype(np.float64)).astype(F32)), 'pp_ts': ts}, EXPO_EST, CU_EST)
res = [_rarm(a) if a.startswith('R=') else _varm(a) if a.startswith('V=') else _warm(a) if a.startswith('W=') else _sarm(a) if a.startswith('S=') else _parm(a) if a.startswith('P=') else _qarm(a) if a.startswith('Q=') else ARMS[a]() for a in sel]"""
open(p, 'w', encoding='utf-8').write(s.replace(a, b)); print('ok')
