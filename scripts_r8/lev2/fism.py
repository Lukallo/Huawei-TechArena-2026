# M5: asymmetric item-to-item choice model (FISM-style) trained as an 11-way softmax (10 slate items + no-click)
# on every train event with e_ts < cut. Query = recency-weighted sum of HISTORY-side embeddings E[h] of the event's
# visible history; candidate side = separate embeddings F[i] + bias. Outside option = c0 + c1*log(1+len(hist)).
# Score of a target row = log P(choose item) under the model (keeps the between-event part).
import sys, time, numpy as np, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0].rsplit("\\", 1)[0]); from common import CUTS, R
leg = sys.argv[1]; DIM = int(sys.argv[2]) if len(sys.argv) > 2 else 32; EP = int(sys.argv[3]) if len(sys.argv) > 3 else 3
TAU = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0; SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0; TAG = sys.argv[6] if len(sys.argv) > 6 else "m5"
REG = float(sys.argv[7]) if len(sys.argv) > 7 else 1e-6
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(4)
NI, L = 50000, 50
t0 = time.time(); T = dict(np.load(R + "data/train.npz")); C = CUTS[leg]
def hist_mat(src, evs):
    ho = src["h_off"]; H = np.full((len(evs), L), NI, np.int64); A = np.zeros((len(evs), L), np.float32); n = np.zeros(len(evs), np.float32)
    for k, e in enumerate(evs):
        a, b = ho[e], ho[e + 1]; a = max(a, b - L); m = b - a
        if m > 0:
            H[k, :m] = src["h_item"][a:b]; A[k, :m] = (src["e_ts"][e] - src["h_ts"][a:b]) / 86400.; n[k] = m
    return H, A, n
# training events (< cut), slates are 10 contiguous rows per event
def slates(src, evs):
    o = np.argsort(src["r_ev"], kind="stable"); se = src["r_ev"][o]; st = np.searchsorted(se, evs); ri = o[st[:, None] + np.arange(10)]
    assert (src["r_ev"][ri] == evs[:, None]).all(); return ri
ev_tr = np.where(T["e_ts"] < C)[0]; ri = slates(T, ev_tr)
items = T["r_item"][ri]; clk = T["r_click"][ri]
lab = np.where(clk.sum(1) > 0, clk.argmax(1), 10)
H, A, n = hist_mat(T, ev_tr); print(leg, "train events", len(ev_tr), "hist", time.time() - t0, flush=True)
E = torch.nn.Embedding(NI + 1, DIM, padding_idx=NI); F = torch.nn.Embedding(NI, DIM); b = torch.nn.Embedding(NI, 1)
torch.nn.init.normal_(E.weight, 0, 0.05); torch.nn.init.normal_(F.weight, 0, 0.05); torch.nn.init.zeros_(b.weight)
with torch.no_grad(): E.weight[NI].zero_()
c = torch.nn.Parameter(torch.zeros(2)); NU = 54456
Pu = torch.nn.Embedding(NU, DIM); ou = torch.nn.Embedding(NU, 1); torch.nn.init.zeros_(Pu.weight); torch.nn.init.zeros_(ou.weight)
opt = torch.optim.Adam(list(E.parameters()) + list(F.parameters()) + list(b.parameters()) + [c] + list(Pu.parameters()) + list(ou.parameters()), lr=0.01)
tU = torch.from_numpy(T["e_user"][ev_tr].astype(np.int64))
tH, tA, tn = torch.from_numpy(H), torch.from_numpy(A), torch.from_numpy(n); tI = torch.from_numpy(items.astype(np.int64)); tY = torch.from_numpy(lab)
def util(Hb, Ab, nb, Ib, Ub):
    w = torch.exp(-Ab / TAU) * (Hb < NI); q = (E(Hb) * w.unsqueeze(-1)).sum(1) / torch.sqrt(nb.clamp(min=1)).unsqueeze(-1) + Pu(Ub)
    s = (q.unsqueeze(1) * F(Ib)).sum(-1) + b(Ib).squeeze(-1)
    out = c[0] + c[1] * torch.log1p(nb) + ou(Ub).squeeze(-1); return s, out
BS = 2048
for ep in range(EP):
    perm = torch.randperm(len(ev_tr)); tot = 0.
    for k in range(0, len(perm), BS):
        j = perm[k:k + BS]; s, out = util(tH[j], tA[j], tn[j], tI[j], tU[j])
        logits = torch.cat([s, out.unsqueeze(1)], 1); loss = torch.nn.functional.cross_entropy(logits, tY[j])
        reg = REG * (E(tH[j]).pow(2).sum() + F(tI[j]).pow(2).sum() + 10 * Pu(tU[j]).pow(2).sum() + 10 * ou(tU[j]).pow(2).sum()) / len(j)
        opt.zero_grad(); (loss + reg).backward(); opt.step(); tot += loss.item() * len(j)
    print(leg, "epoch", ep, "loss", tot / len(perm), time.time() - t0, flush=True)
# score targets
if leg == "ev":
    S = dict(np.load(R + "data/eval.npz")); P = np.load(R + "data/r8/pool_r6_rg.npz"); ix = {r: i for i, r in enumerate(S["r_rowid"].astype(str))}
    rows = np.array([ix[r] for r in P["ev_rowid"].astype(str)])
else:
    S = T; rows = (np.load(R + "data/r8/pool_r6_rg.npz")["va_rowidx"] if leg == "va" else np.load(R + "data/r8/d6/box5_d6_rows.npy")).astype(np.int64)
ev_t = S["r_ev"][rows]; ue, inv = np.unique(ev_t, return_inverse=True); I2 = S["r_item"][slates(S, ue)]
H2, A2, n2 = hist_mat(S, ue)
with torch.no_grad():
    s, out = util(torch.from_numpy(H2), torch.from_numpy(A2), torch.from_numpy(n2), torch.from_numpy(I2.astype(np.int64)), torch.from_numpy(S["e_user"][ue].astype(np.int64)))
    lp = torch.log_softmax(torch.cat([s, out.unsqueeze(1)], 1), 1)[:, :10].numpy()
pos = np.array([np.where(I2[inv[k]] == S["r_item"][rows[k]])[0][0] for k in range(len(rows))])
sc = lp[inv, pos].astype(np.float32); np.save(__file__.replace("fism.py", f"{TAG}_{leg}.npy"), sc)
if leg != "ev":
    from sklearn.metrics import roc_auc_score; print(leg, "AUC", roc_auc_score(S["r_click"][rows], sc), flush=True)
print("done", time.time() - t0)
