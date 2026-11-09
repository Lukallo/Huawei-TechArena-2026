#!/usr/bin/env python3
"""osprey R73g: the J26 MNL slate transformer (r5b_slatenet_expo.py features-only path: 2-layer self-attention ACROSS the 10
candidates, 11-way softmax with a pooled no-click utility; inputs = cache X + the exposure branch) PLUS a GROUNDED item-id path:
  c_j = V_b[item_j] + delta[item_j]          (V_b = R25 vectors fitted at the event's own block cutoff b; delta = a learned 8-d
                                              per-item correction, zero init, weight decay WD_EMB, so ids can only REFINE R25;
                                              cold / unseen items have V_b ~ their R25 value and delta stays ~0)
  u   = attention pooling over the event's own <= 20 history items' c_h (a learned query; masked pads)
  tok_j = feat(x_j) + Pc(c_j) + Pu(u) ;  utility_j += a * <u, c_j>   (the taste dot as an explicit term)
Leak guard: training rows of block d use V at c_d (data < c_d only); val rows use V at C4.
  EXPO_TR/EXPO_VA (J26 arm-a inputs) VDIR=box/work/k24 VTAG=_r25g LOSS=mnl SEED=s TAG=x DATA_DIR=<K24 cache> CACHE_PRE=v_ \
    WD_EMB=1e-3 python box/osprey_r73.py val
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(root, "r5b_slatenet_expo.py")).read()
for old, env in (('"data/r5b_expo_spec_tr.npy"', "EXPO_TR"), ('"data/r5b_expo_spec_va.npy"', "EXPO_VA"),
                 ('"data/r5b_expo_final_tr.npy"', "EXPO_TR"), ('"data/r5b_expo_final_ev.npy"', "EXPO_EV")):
    assert old in src, old
    src = src.replace(old, f'os.environ["{env}"]')
P = [
    # event tensors: + block index per event (cut day of the event's block), so the model reads V at that block's cutoff
    ('    return (torch.from_numpy(X.reshape(-1, 10, X.shape[1])), torch.from_numpy(D["r_item"][R].reshape(-1, 10).astype(np.int64)),\n'
     '            torch.from_numpy(H[e]), torch.from_numpy(G[e]), torch.from_numpy(XE.reshape(-1, 10, XE.shape[1])))\n',
     '    ets_ = D["e_ts"][e]; T0_ = 1737331200\n'
     '    if D is E:\n'
     '        b_ = np.full(len(e), 7)\n'
     '    elif len(e) and ets_.min() >= T0_ + 4 * 86400 and MODE == "val" and len(e) < 200000:\n'
     '        b_ = np.full(len(e), 4)\n'
     '    else:   # training blocks: rows are concatenated block by block, each block sorted by time\n'
     '        b_ = np.zeros(len(e), np.int64); st_ = np.r_[0, np.flatnonzero(np.diff(ets_) < 0) + 1]\n'
     '        for k_, s_ in enumerate(st_):\n'
     '            b_[s_:] = k_ + 1\n'
     '        assert (ets_ >= T0_ + b_ * 86400).all(), "event before its block cutoff"\n'
     '    return (torch.from_numpy(X.reshape(-1, 10, X.shape[1])), torch.from_numpy(D["r_item"][R].reshape(-1, 10).astype(np.int64)),\n'
     '            torch.from_numpy(H[e]), torch.from_numpy(G[e]), torch.from_numpy(XE.reshape(-1, 10, XE.shape[1])), torch.from_numpy(b_))\n'),
    # model: grounded id path
    ('        self.item = nn.Embedding(NI + 1, d, padding_idx=NI)\n        nn.init.normal_(self.item.weight, std=0.05)\n',
     '        self.item = nn.Embedding(NI + 1, 8, padding_idx=NI); nn.init.zeros_(self.item.weight)   # delta on R25 (WD_EMB group)\n'
     '        _VD, _VT = os.environ.get("VDIR", "box/work/k24"), os.environ.get("VTAG", "_r25g")\n'
     '        _Vs = []\n'
     '        for _b in range(8):\n'
     '            _p = f"{_VD}/sphfit_c{1737331200 + _b * 86400}_k24{_VT}.npy"\n'
     '            _v = np.load(_p).astype(np.float32) if (_b > 0 and os.path.exists(_p)) else np.zeros((NI, 8), np.float32)\n'
     '            _v = _v / (np.linalg.norm(_v, axis=1, keepdims=True) + 1e-9); _Vs.append(np.r_[_v, np.zeros((1, 8), np.float32)])\n'
     '        self.register_buffer("V0", torch.from_numpy(np.stack(_Vs)))   # (8 cut days, NI + 1, 8)\n'
     '        self.item.weight.requires_grad_(not os.environ.get("R73_FREEZE"))   # R73_FREEZE=1: no id delta (pure grounded path)\n'
     '        self.q = nn.Parameter(torch.zeros(8)); self.Pc = nn.Linear(8, d); self.Pu = nn.Linear(8, d); self.adot = nn.Parameter(torch.tensor(1.0))\n'),
    ('    def forward(self, x, cand, hist, gap, xe):\n        B = x.shape[0]; x = x.float(); xe = xe.float()\n'
     '        if not self.use_items:  # features-only: no per-item parameters to memorise\n            tok = self.feat(x)\n',
     '    def forward(self, x, cand, hist, gap, xe, blk):\n        B = x.shape[0]; x = x.float(); xe = xe.float()\n'
     '        if not self.use_items:  # features-only path + grounded id path (osprey R73g)\n'
     '            V0f = self.V0.view(-1, 8); ob = (blk * (NI + 1))[:, None]          # flat (cut day x item) lookup, no per-event copy\n'
     '            c = V0f[ob + cand] + self.item(cand)\n'
     '            hv = V0f[ob + hist] + self.item(hist)\n'
     '            att = (hv @ self.q).masked_fill(hist == NI, -1e9); w_ = torch.softmax(att, 1) * (hist != NI).float()\n'
     '            u = (w_[..., None] * hv).sum(1); u = u / (u.norm(dim=-1, keepdim=True) + 1e-6)\n'
     '            tok = self.feat(x) + self.Pc(c) + self.Pu(u)[:, None]\n'),
    ('            out = self.head2(torch.cat([z, tok], -1)).squeeze(-1) + self.expo(xe).squeeze(-1)  # share-only exposure\n',
     '            out = self.head2(torch.cat([z, tok], -1)).squeeze(-1) + self.expo(xe).squeeze(-1) + self.adot * (c * u[:, None]).sum(-1)\n'),
]
for o, n in P:
    assert src.count(o) == 1, o[:90]
    src = src.replace(o, n)
if os.environ.get("R73_COMPILE_ONLY"):
    compile(src, "r5b+r73g", "exec"); print("PATCH_OK"); sys.exit(0)
sys.argv = [os.path.join(root, "r5b_slatenet_expo.py")] + sys.argv[1:]
sys.path.insert(0, root)
exec(compile(src, "r5b_slatenet_expo.py+r73g", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
