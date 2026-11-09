#!/usr/bin/env python3
"""osprey R54: r5b_slatenet_expo.py (unchanged on disk) exec'd as box/box3_mnlx.py does (EXPO_TR/VA/EV from env), PLUS a per-user
temperature: the LAST 4 columns of the exposure input are (g_nu, 1-drift, thin<6, g_ni) from box/osprey_gatecols.py, and the features-only
branch becomes
    u_j = head2(z_j, tok_j) * softplus(a0 + a1 g_nu + a2 (1-drift) + a3 thin) + b * g_ni + expo(xe_j[:-4])
(gate initialised to softplus(0.5413) = 1, b = 0, so the start equals J26). Everything else is the J26 recipe.
  EXPO_TR=... EXPO_VA=... LOSS=mnl SEED=s TAG=x DATA_DIR=<cache> CACHE_PRE=v_ python box/osprey_mnlx_gate.py val   (and ... final)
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
    ('        self.expo = nn.Sequential(nn.Linear(nfe, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))\n',
     '        self.expo = nn.Sequential(nn.Linear(nfe - 4, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))\n'
     '        self.gate = nn.Linear(3, 1); nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias, 0.5413)\n'
     '        self.bpop = nn.Parameter(torch.zeros(1))\n'),
    ('            out = self.head2(torch.cat([z, tok], -1)).squeeze(-1) + self.expo(xe).squeeze(-1)  # share-only exposure\n',
     '            g = torch.nn.functional.softplus(self.gate(xe[..., -4:-1])).squeeze(-1)\n'
     '            out = self.head2(torch.cat([z, tok], -1)).squeeze(-1) * g + self.bpop * xe[..., -1] + self.expo(xe[..., :-4]).squeeze(-1)\n'),
]
for o, n in P:
    assert src.count(o) == 1, o[:70]
    src = src.replace(o, n)
if os.environ.get("GATE_COMPILE_ONLY"):
    compile(src, "r5b_slatenet_expo.py+gate", "exec"); print("PATCH_OK"); sys.exit(0)
sys.argv = [os.path.join(root, "r5b_slatenet_expo.py")] + sys.argv[1:]
sys.path.insert(0, root)
exec(compile(src, "r5b_slatenet_expo.py+gate", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
