#!/usr/bin/env python3
"""DeepFM + DCN (Cross Network) base model for click prediction — the standard CTR-competition architecture we
lack. Different from SlateNet (FM dot-product + explicit feature crosses, not transformer attention), so its
errors are independent -> ensemble value. Overfit controls (the reason free-embedding NNs failed here): item
embeddings warm-started from our SVD/fine-tune vectors + weight decay (stay near a good solution); the user
vector is the history-mean of item embeddings (SVD++ style), NOT a free per-user parameter (avoids the
incidental-parameter overfit); dropout + early stopping.

  python deepfm.py val     # eval-like (CACHE_PRE=v4loo_) cache: report AUC, taste-only AUC, blend with GBDT
  python deepfm.py final    # train on final cache, write data/deepfm_ev_seed{SEED}.npy
"""
import os, sys, time
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
sys.argv0 = sys.argv
from slatenet import padded, prep, event_tensors, NI, HL  # reuse data pipeline
torch.set_num_threads(int(os.environ.get("NTHREAD", 14))); torch.manual_seed(int(os.environ.get("SEED", 0)))
F32 = np.float32; D = int(os.environ.get("DIM", 16)); EPOCHS = int(os.environ.get("EPOCHS", 20))
MODE = sys.argv[1] if len(sys.argv) > 1 else "val"
PRE = os.environ.get("CACHE_PRE", "v4loo_" if MODE == "val" else "")
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))

def svd_init():
    """8-D fine-tuned sphere vectors from this mode's cutoff, padded to D, for embedding warm-start. Never a later
    cutoff: in val mode those vectors were fitted on the validation targets' own clicks."""
    day = int(os.environ.get("VAL_DAY", 4)) if MODE == "val" else 7  # v4loo_ caches = VAL_DAY 4
    path = f"data/ft_c{1737331200 + day * 86400}_k14_r0.4_c0.35_e8.npz"
    if not os.path.exists(path):
        print(f"{path} missing: random embedding init", flush=True); return None
    V = np.load(path)["V"].astype(F32); Vc = V - V.mean(0)
    W = np.linalg.svd(Vc, full_matrices=False)[2][:8]; V8 = Vc @ W.T
    V8 = (V8 / (np.linalg.norm(V8, axis=1, keepdims=True) + 1e-9)).astype(F32)
    emb = np.zeros((NI + 1, D), F32); emb[:NI, :8] = V8 * 1.0
    return emb

class CrossNet(nn.Module):
    def __init__(self, dim, n=3):
        super().__init__(); self.w = nn.ModuleList([nn.Linear(dim, 1, bias=True) for _ in range(n)])
    def forward(self, x0):
        x = x0
        for lin in self.w: x = x0 * lin(x) + x
        return x

class DeepFM(nn.Module):
    def __init__(self, nf, init=None):
        super().__init__()
        self.item = nn.Embedding(NI + 1, D, padding_idx=NI)
        if init is not None: self.item.weight.data = torch.from_numpy(init)
        else: nn.init.normal_(self.item.weight, std=0.05)
        self.gap = nn.Linear(1, 1)
        self.feat_lin = nn.Linear(nf, 1)
        din = nf + 2 * D
        self.cross = CrossNet(din, 3)
        self.deep = nn.Sequential(nn.Linear(din, 256), nn.GELU(), nn.Dropout(0.3),
                                  nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 1))
        self.out = nn.Linear(din + 1, 1)          # combine cross output + fm dot
        self.beta = nn.Parameter(torch.tensor([4.0]))
    def user_vec(self, hist, gap):
        w = torch.sigmoid(self.gap(gap[..., None])).squeeze(-1) * (hist != NI).float()   # gap-gated weights
        he = self.item(hist) * w[..., None]
        return he.sum(1) / (w.sum(1, keepdim=True) + 1e-6)                                 # B x D
    def forward(self, x, cand, hist, gap):
        B = x.shape[0]
        u = self.user_vec(hist, gap)                      # B x D
        ce = self.item(cand)                              # B x 10 x D
        fm = self.beta * (u[:, None] * ce).sum(-1, keepdim=True)   # B x 10 x 1  (taste dot)
        ub = u[:, None].expand(-1, 10, -1)
        z = torch.cat([x, ce, ub], -1)                    # B x 10 x din
        cr = self.cross(z); dp = self.deep(z)
        return (self.out(torch.cat([cr, fm], -1)) + dp + self.feat_lin(x)).squeeze(-1)     # B x 10

def run(Xf, R, D_):
    X, _ = prep(Xf); return event_tensors(D_, R, X)

if MODE == "val":
    Xtr, st = prep(np.load(f"data/{PRE}Xtr.npy")); ytr = np.load(f"data/{PRE}ytr.npy")
    Xva, _ = prep(np.load(f"data/{PRE}Xva.npy"), st); yva = np.load(f"data/{PRE}yva.npy")
    tr = event_tensors(T, np.load(f"data/{PRE}Rtr.npy"), Xtr)
    va = event_tensors(T, np.load(f"data/{PRE}Rva.npy"), Xva)
    ytr_e = torch.from_numpy(ytr.reshape(-1, 10).astype(F32)); nf = tr[0].shape[2]
    # taste-only (eval-faithful) mask + GBDT preds for blend check
    cols = open(f"data/{PRE}cols.txt").read().split(); ri = cols.index("in_hist_cnt")
    rep_ev = (np.load(f"data/{PRE}Xva.npy")[: (len(yva)//10)*10, ri] > 0).reshape(-1, 10).max(1)
else:
    Xtr, st = prep(np.load("data/final_Xtr.npy")); ytr = np.load("data/final_ytr.npy")
    tr = event_tensors(T, np.load("data/final_Rtr.npy"), Xtr)
    ev = event_tensors(E, np.load("data/final_Rev.npy"), prep(np.load("data/final_Xev.npy"), st)[0])
    ytr_e = torch.from_numpy(ytr.reshape(-1, 10).astype(F32)); nf = tr[0].shape[2]

model = DeepFM(nf, svd_init())
emb = [model.item.weight]; rest = [p for n, p in model.named_parameters() if n != "item.weight"]
opt = torch.optim.Adam([{"params": emb, "weight_decay": 1e-4}, {"params": rest, "weight_decay": 1e-6}], lr=2e-3)
lossf = nn.BCEWithLogitsLoss()
n = tr[0].shape[0]; bs = 512; t0 = time.time(); best = 0; patience = 0
def predict(tens):
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, tens[0].shape[0], 4096):
            out.append(torch.sigmoid(model(*[t[s:s+4096] for t in tens])).numpy())
    return np.concatenate(out).ravel()
for ep in range(EPOCHS):
    model.train(); perm = torch.randperm(n)
    for s in range(0, n, bs):
        idx = perm[s:s+bs]
        logit = model(*[t[idx] for t in tr])
        loss = lossf(logit.reshape(-1), ytr_e[idx].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    if MODE == "val":
        p = predict(va); auc = roc_auc_score(yva, p)
        to = roc_auc_score(yva[np.repeat(rep_ev, 10) == False], p[np.repeat(rep_ev, 10) == False])
        print(f"ep{ep+1}: val AUC {auc:.5f}  taste-only {to:.5f}  ({time.time()-t0:.0f}s)", flush=True)
        if to > best: best = to; patience = 0
        else:
            patience += 1
            if patience >= 3: print("early stop"); break
    else:
        print(f"ep{ep+1} done ({time.time()-t0:.0f}s)", flush=True)
if MODE == "val":
    print(f"BEST taste-only AUC {best:.5f}", flush=True)
else:
    sd = os.environ.get("SEED", 0); np.save(f"data/deepfm_ev_seed{sd}.npy", predict(ev))
    print(f"saved data/deepfm_ev_seed{sd}.npy", flush=True)
