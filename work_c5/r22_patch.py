# R22 exposure-propensity skips, added to tools/loop/mg_r10x_sphfit.py (switches off by default = unchanged behaviour).
#   R22_OFF=1  utility offset lam * log(q_u(g_k) / p(g_k)) on every slate item and warm-up companion (lam fitted, init 0)
#   R22_SKW=1  skip vectors in the user query weighted by clip(1 / (KG * q_u(g_k)), 0.2, 5) (rare-for-u group skips count more)
# q_u = user's K20 exposure-group mix from impressions < c, smoothed (counts + 20 * global) / (n + 20); groups from the pre-c
# impression basis (mg_c4_twin3_common.basis), cached at $OUT_DIR/r22_groups_c{c}.npy.
s = open('tools/loop/mg_r10x_sphfit.py', encoding='utf-8').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
rep('WEV_t = torch.as_tensor(WEV); WW_t = torch.as_tensor(WW)', '''WEV_t = torch.as_tensor(WEV); WW_t = torch.as_tensor(WW)
R22O = int(os.environ.get("R22_OFF", 0)); R22S = int(os.environ.get("R22_SKW", 0))
if R22O or R22S:
    out = out.replace(".npy", f"_r22o{R22O}s{R22S}.npy")
    _gf = f"{os.environ.get('OUT_DIR', 'work_c5')}/r22_groups_c{c}.npy"
    _im = T["r_ts"] < c; _iu = T["r_user"][_im].astype(np.int64); _ii = T["r_item"][_im].astype(np.int64)
    if os.path.exists(_gf): glab = np.load(_gf)
    else:
        sys.path.insert(0, "tools/loop"); from mg_c4_twin3_common import basis
        _, glab, _ = basis(_iu, _ii); glab = np.maximum(glab, 0); np.save(_gf, glab)
    KG = int(glab.max()) + 1
    _ug = np.bincount(_iu * KG + glab[_ii], minlength=NU * KG).reshape(NU, KG).astype(np.float64); _pg = _ug.sum(0) / _ug.sum()
    _q = (_ug + 20 * _pg) / (_ug.sum(1, keepdims=True) + 20)
    LIFT_t = torch.as_tensor(np.log(_q / _pg).astype(np.float32)); GL_t = torch.as_tensor(glab)
    WSK = np.clip(1.0 / (KG * _q), 0.2, 5.0).astype(np.float32); WSK_t = torch.as_tensor(WSK)
    log(f"  R22: K{KG} groups, lift sd {float(LIFT_t.std()):.3f}, skip weight range {WSK.min():.2f}-{WSK.max():.2f} (mean {WSK.mean():.2f})")
else:
    LIFT_t = GL_t = WSK_t = None
lam = torch.nn.Parameter(torch.tensor(0.0))''')
rep('opt_s = torch.optim.Adam([beta, gam, c0, alpha, c1, betaw], lr=0.01)', 'opt_s = torch.optim.Adam([beta, gam, c0, alpha, c1, betaw, lam], lr=0.01)')
# weighted skip sums + weighted skip normaliser
rep('''def sums():
    return (torch.zeros(NU, D).index_add_(0, cu_t, V[ci_t]), torch.zeros(NU, D).index_add_(0, su_t, V[si_t]))''',
'''if R22S:
    _wsk_cell = WSK_t[su_t, GL_t[si_t]]; nsk_t = torch.zeros(NU).index_add_(0, su_t, _wsk_cell)
def sums():
    if R22S:
        return (torch.zeros(NU, D).index_add_(0, cu_t, V[ci_t]), torch.zeros(NU, D).index_add_(0, su_t, V[si_t] * _wsk_cell[:, None]))
    return (torch.zeros(NU, D).index_add_(0, cu_t, V[ci_t]), torch.zeros(NU, D).index_add_(0, su_t, V[si_t]))''')
rep('''    mk = (own_sk >= 0).float(); ns = nsk_t[u] - mk.sum(1)
    qs = (S[u] - (V[own_sk.clamp(min=0)] * mk[..., None]).sum(1)) / ns.clamp(min=1)[:, None]''',
'''    mk = (own_sk >= 0).float()
    if R22S: mk = mk * WSK_t[u[:, None], GL_t[own_sk.clamp(min=0)]]
    ns = nsk_t[u] - mk.sum(1)
    qs = (S[u] - (V[own_sk.clamp(min=0)] * mk[..., None]).sum(1)) / ns.clamp(min=1)[:, None]''')
# utility offsets
rep('    z = beta * torch.einsum("bd,bkd->bk", q, V[C]) + gam * tt(rep[ev])',
    '    z = beta * torch.einsum("bd,bkd->bk", q, V[C]) + gam * tt(rep[ev])\n    if R22O: z = z + lam * LIFT_t[u[:, None], GL_t[C]]')
rep('    z = (betaw if XWB else beta) * torch.einsum("bd,bkd->bk", q, V[C])',
    '    z = (betaw if XWB else beta) * torch.einsum("bd,bkd->bk", q, V[C])\n    if R22O: z = z + lam * LIFT_t[u[:, None], GL_t[C]]')
rep('betaw {float(betaw):.2f} c1 {float(c1):.2f}', 'betaw {float(betaw):.2f} c1 {float(c1):.2f} lam {float(lam):.3f}')
open('tools/loop/mg_r10x_sphfit.py', 'w', encoding='utf-8').write(s); print('patched')
