p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
# item-side kappa and samples (R109), computed once after the user kappa
a = "kap = np.clip(((g * mu).sum(1) + trH / 8).numpy(), 0.5, None) * KS; del z, lse, p, Vc, mvec"
assert s.count(a) == 1
s = s.replace(a, a + """
ITEMPP = int(os.environ.get('ITEMPP', 0)); SV = int(os.environ.get('SV', 10))
if ITEMPP:   # R109: kappa_i = tangent Fisher trace / 7 at V_MAP: beta^2 sum over showings of p(1-p)(1-(u.v)^2)
    _z = B * torch.einsum('ed,ekd->ek', mu[eu], V[Ce]); _l = torch.logsumexp(torch.cat([_z, torch.full((len(_z), 1), C)], 1), 1); _p = torch.exp(_z - _l[:, None])
    _uv = torch.einsum('ed,ekd->ek', mu[eu], V[Ce]); _w = (B ** 2) * _p * (1 - _p) * (1 - _uv ** 2) / 7
    kap_i = np.clip(torch.zeros(NI).index_add_(0, Cf, _w.reshape(-1)).numpy(), 5, 5000); del _z, _l, _p, _uv, _w
    print('R109 kappa_i quantiles 1/10/50/90/99 %:', np.round(np.percentile(kap_i, [1, 10, 50, 90, 99]), 1),
          f'share < 20: {(kap_i < 20).mean():.3f}', flush=True)""")
# use sampled item vectors in the val predictive: sample index k pairs with item sample k % SV
a = "    Vv = V[torch.from_numpy(ti.reshape(-1, 10))]; pred = np.zeros((len(eu_v), 10))"
assert s.count(a) == 1
s = s.replace(a, a + """
    if ITEMPP:
        _items = np.unique(ti); VS = np.zeros((NI, SV, 8), np.float32); VS[_items] = vmf(V.numpy()[_items].astype(np.float64), kap_i[_items], SV)
        VS_t = torch.from_numpy(VS); kidx = torch.arange(K) % SV""")
a = "        zz = B * torch.einsum('nkd,nid->nki', S, Vv[a:b_]); l = torch.logsumexp(torch.cat([zz, cs[:, :, None]], 2), 2)\n        pred[a:b_]"
assert s.count(a) == 1
s = s.replace(a, """        if ITEMPP:
            Vk = VS_t[torch.from_numpy(ti.reshape(-1, 10)[a:b_])][:, :, kidx, :]          # (n, 10 items, K, 8)
            zz = B * torch.einsum('nkd,nikd->nki', S, Vk)
        else:
            zz = B * torch.einsum('nkd,nid->nki', S, Vv[a:b_])
        l = torch.logsumexp(torch.cat([zz, cs[:, :, None]], 2), 2)
        pred[a:b_]""")
s = s.replace("+ (f'_lw{LWARM:g}' if LWARM != 1 else '') + '_va.npy'", "+ (f'_lw{LWARM:g}' if LWARM != 1 else '') + ('_itempp' if ITEMPP else '') + '_va.npy'")
open(p, 'w', encoding='utf-8').write(s); print('ok')
