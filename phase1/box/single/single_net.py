#!/usr/bin/env python3
"""SINGLE core (box4; spec box/single/SINGLE_SPEC.md, tyler). r5b_slatenet_expo.py's definitions exec'd UNCHANGED (prep, padded,
event_tensors, SlateNet, predict, train) + a SingleNet subclass that adds the spec's terms INSIDE the 11-way softmax:
  candidate j:  z_ej  += beta[nb(e)] * t_ej  (TB=1)  +  w[seg(e), grp(j)]  (SG=1)  +  b[grp(j)]  (IB=1)
  no-click:     z_e0  += c[seg(e)] + gamma * ehc(e)  (OC=1)
  SEGX=1:       candidate token += E_seg[seg(e)] (21 x d, init 0) before the slate transformer (tyler 21:00, term 6)
  LAGCAP=48:    cache cols hrs_since_cut / u_since_last_imp_h fed as min(x, 48) (before prep)
  t = the cache's postJ (raw), standardised with the TRAINING rows' mean / sd (declared); nb = own-history-length bucket
  {0, 1-2, 3-5, 6-10, 11-20, 21+}; seg / grp / ehc = per-ROW files from box1's single_seggrp.py, aligned to {PRE}Rtr / Rva / final_Rtr /
  final_Rev (seg and ehc constant within an event; asserted). Init: beta 1.0, w / b / c / gamma 0. Weight decay 1e-3 on w / b / c / gamma.
All flags off (the default) == the plain R60 slatenet (paired CONTROL, same seed). LOSS must be mnl.
  val:   LOSS=mnl SEED=0 TAG=x DATA_DIR=<cache> CACHE_PRE=<pre> EXPO_TR=.. EXPO_VA=.. [SG=1 TB=1 IB=1 OC=1 LAGCAP=48]
         SEG_TR=.. SEG_TE=.. GRP_TR=.. GRP_TE=.. EHC_TR=.. EHC_TE=.. R_TR=<box1 Rtr> R_TE=<box1 Rva|Rev> python box/single/single_net.py val
  final: same with EXPO_TR / EXPO_EV, FINAL_K, ... python box/single/single_net.py final
"""
import os, sys
import numpy as np

H = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = open(os.path.join(H, "r5b_slatenet_expo.py")).read()
defs, _main = src.split('\nif __name__ == "__main__":', 1)
old = '    emb = [model.item.weight]; rest = [p for n, p in model.named_parameters() if n != "item.weight"]\n'
assert defs.count(old) == 1
defs = defs.replace(old, '    emb = [model.item.weight]; XN = ("s_beta", "s_W", "s_bg", "s_c", "s_gamma", "s_Eseg")\n'
                    '    rest = [p for n, p in model.named_parameters() if n != "item.weight" and n not in XN]\n'
                    '    extra = [p for n, p in model.named_parameters() if n in XN]\n')
old = '                             {"params": [noclick], "weight_decay": 0.0}], lr=1e-3)\n'
assert defs.count(old) == 1
defs = defs.replace(old, '                             {"params": [noclick], "weight_decay": 0.0}, {"params": extra, "weight_decay": 1e-3}], lr=1e-3)\n')
g = {"__name__": "single_defs", "__file__": os.path.join(H, "r5b_slatenet_expo.py")}
exec(compile(defs, "r5b_slatenet_expo.py+single", "exec"), g)
torch, nn = g["torch"], g["nn"]; assert g["MNL"], "SINGLE needs LOSS=mnl"
F = lambda k: os.environ.get(k) == "1"
SG, TB, IB, OC, SEGX = F("SG"), F("TB"), F("IB"), F("OC"), F("SEGX"); LAGCAP = float(os.environ.get("LAGCAP", 0))
NSEG, NGRP = 21, 20
Base = g["SlateNet"]


class SingleNet(Base):
    def __init__(self, nf, nfe, **kw):
        super().__init__(nf, nfe, **kw)
        self.s_beta = nn.Parameter(torch.full((6,), 1.0 if TB else 0.0), requires_grad=TB)
        self.s_W = nn.Parameter(torch.zeros(NSEG, NGRP), requires_grad=SG)
        self.s_bg = nn.Parameter(torch.zeros(NGRP), requires_grad=IB)
        self.s_c = nn.Parameter(torch.zeros(NSEG), requires_grad=OC)
        self.s_gamma = nn.Parameter(torch.zeros(1), requires_grad=OC)
        if SEGX:   # tyler 21:00 term (6): tok = feat(x) + E_seg[seg(e)], E_seg init 0 (no RNG draw), weight decay 1e-3; only built when on
            self.s_Eseg = nn.Parameter(torch.zeros(NSEG, self.cls.shape[-1])); self._feat0 = self.feat; self._sg = None
            outer = self
            class _SegFeat(nn.Module):
                def __init__(s_): super().__init__(); s_.inner = outer._feat0
                def forward(s_, x): return s_.inner(x) + outer.s_Eseg[outer._sg][:, None, :]
            self.feat = _SegFeat()

    def forward(self, x, cand, hist, gap, xe, t, nb, sg, gp, eh):
        assert not self.use_items, 'SINGLE needs the features-only tower (item path returns 10 logits, no no-click column)'   # tyler 20:54 (2)
        if SEGX: self._sg = sg
        out = super().forward(x, cand, hist, gap, xe); assert out.shape[1] == 11, out.shape
        cand_u = out[:, :10]; nc = out[:, 10]
        if TB: cand_u = cand_u + self.s_beta[nb][:, None] * t
        if SG: cand_u = cand_u + self.s_W[sg[:, None], gp]
        if IB: cand_u = cand_u + self.s_bg[gp]
        if OC: nc = nc + self.s_c[sg] + self.s_gamma * eh
        return torch.cat([cand_u, nc[:, None]], 1)


g["SlateNet"] = SingleNet   # train() builds SlateNet(...) from its own globals


def extras(D, R, Xraw, cols, seg_f, grp_f, ehc_f, tstat, r_f=None):
    # tyler 20:54 (1): box1's shipped row file must equal this cache's R before any per-row SEG / GRP / EHC file is trusted
    if seg_f or grp_f or ehc_f:
        assert r_f, 'per-row SEG / GRP / EHC given without its row file (R_TR / R_TE)'; assert np.array_equal(np.load(r_f), R), f'{r_f} != cache R'
    ev = D["r_ev"][R].reshape(-1, 10); e = ev[:, 0]
    t = Xraw[:, cols.index("postJ")].astype(np.float64)
    if tstat is None: tstat = (t.mean(), t.std())
    t = ((t - tstat[0]) / tstat[1]).reshape(-1, 10)
    hl = np.diff(D["h_off"])[e]; nb = np.digitize(hl, [1, 3, 6, 11, 21])
    n = len(e)
    def per_ev(f, dt):
        if not f: return np.zeros(n, dt)
        a = np.load(f).reshape(-1, 10); assert len(a) == n and (a == a[:, :1]).all(), f"{f}: not per-row / not constant in event"; return a[:, 0].astype(dt)
    sg = per_ev(seg_f, np.int64); eh = per_ev(ehc_f, np.float32)
    assert np.isfinite(eh).all(), f'{ehc_f}: non-finite ehc (oldboy 21:22: MoM a, b -> 0 at early cuts)'
    gp = np.load(grp_f).reshape(-1, 10).astype(np.int64) if grp_f else np.zeros((n, 10), np.int64)
    assert gp.shape == (n, 10) and sg.max() < NSEG and gp.max() < NGRP
    T_ = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a).astype(dt))
    return (T_(t, np.float32), T_(nb, np.int64), T_(sg, np.int64), T_(gp, np.int64), T_(eh, np.float32)), tstat


def loadX(path, cols):
    X = np.array(np.load(path, mmap_mode="r"), np.float32)
    if LAGCAP > 0:
        for c in ("hrs_since_cut", "u_since_last_imp_h"):
            j = cols.index(c); X[:, j] = np.minimum(X[:, j], LAGCAP)
    return X


if __name__ == "__main__":
    MODE, DATA, PRE, SEED, TAG = g["MODE"], g["DATA"], g["PRE"], g["SEED"], g["TAG"]; T, E = g["T"], g["E"]
    prep, event_tensors, train, predict = g["prep"], g["event_tensors"], g["train"], g["predict"]
    ev_ = os.environ.get
    print(f"SINGLE flags: SG {SG} TB {TB} IB {IB} OC {OC} SEGX {SEGX} LAGCAP {LAGCAP}; seed {SEED}; tag {TAG}", flush=True)
    if MODE == "val":
        cols = open(f"{DATA}/{PRE}cols.txt").read().split()
        Rtr, Rva = np.load(f"{DATA}/{PRE}Rtr.npy"), np.load(f"{DATA}/{PRE}Rva.npy")
        Xr = loadX(f"{DATA}/{PRE}Xtr.npy", cols); xtr, ts = extras(T, Rtr, Xr, cols, ev_("SEG_TR"), ev_("GRP_TR"), ev_("EHC_TR"), None, ev_("R_TR"))
        Xtr, stats = prep(Xr); del Xr; ytr = np.load(f"{DATA}/{PRE}ytr.npy")
        Etr, es = prep(np.load(os.environ["EXPO_TR"])); Eva, _ = prep(np.load(os.environ["EXPO_VA"]), es)
        Xr = loadX(f"{DATA}/{PRE}Xva.npy", cols); xva, _ = extras(T, Rva, Xr, cols, ev_("SEG_TE"), ev_("GRP_TE"), ev_("EHC_TE"), ts, ev_("R_TE"))
        Xva, _ = prep(Xr, stats); del Xr; yva = np.load(f"{DATA}/{PRE}yva.npy")
        tr = event_tensors(T, Rtr, Xtr, Etr) + xtr; del Xtr
        va = event_tensors(T, Rva, Xva, Eva) + xva; del Xva
        model, preds = train(tr, ytr, va, yva)
        p = preds[-1]; np.save(f"{DATA}/{PRE}{TAG}_va_seed{SEED}.npy", p)
        print(f"SINGLE {TAG} seed {SEED}: val AUC {g['roc_auc_score'](yva, p):.5f}; beta {model.s_beta.detach().numpy().round(3).tolist()} "
              f"w sd {model.s_W.detach().std():.3f} c {model.s_c.detach().mean():+.3f} gamma {model.s_gamma.item():+.3f}", flush=True)
    else:
        KF = os.environ.get("FINAL_K", "24"); meta = open(f"{DATA}/final_meta.txt").read()
        assert meta.startswith(f"K_SVD={KF}\n"), f"Q31 guard: {DATA}/final_* is not the K{KF} cache"
        cols = open(f"{DATA}/final_cols.txt").read().split()
        Rtr, Rev = np.load(f"{DATA}/final_Rtr.npy"), np.load(f"{DATA}/final_Rev.npy")
        Xr = loadX(f"{DATA}/final_Xtr.npy", cols); xtr, ts = extras(T, Rtr, Xr, cols, ev_("SEG_TR"), ev_("GRP_TR"), ev_("EHC_TR"), None, ev_("R_TR"))
        Xtr, stats = prep(Xr); del Xr; ytr = np.load(f"{DATA}/final_ytr.npy")
        Etr, es = prep(np.load(os.environ["EXPO_TR"])); Eev, _ = prep(np.load(os.environ["EXPO_EV"]), es)
        Xr = loadX(f"{DATA}/final_Xev.npy", cols); xev, _ = extras(E, Rev, Xr, cols, ev_("SEG_TE"), ev_("GRP_TE"), ev_("EHC_TE"), ts, ev_("R_TE"))
        Xev, _ = prep(Xr, stats); del Xr
        tr = event_tensors(T, Rtr, Xtr, Etr) + xtr; del Xtr
        evt = event_tensors(E, Rev, Xev, Eev) + xev; del Xev
        model, _ = train(tr, ytr)
        np.save(f"{DATA}/{TAG}_ev_seed{SEED}.npy", predict(model, evt)); print(f"saved {DATA}/{TAG}_ev_seed{SEED}.npy", flush=True)
