"""Impression-graph item embeddings: truncated SVD of the user x item IMPRESSION matrix (tf-idf, pre-cutoff), and of the
click matrix. Row columns: cos(candidate, user's past impressions), cos(candidate, rest of own slate),
cos(candidate, own history clicks) in both spaces. va/d6/ev (ev in pool ev_rowid order)."""
import sys, numpy as np, scipy.sparse as sp
START = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0; TAG = sys.argv[2] if len(sys.argv) > 2 else ""; SETS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["va","d6","ev"]
from scipy.sparse.linalg import svds
t = dict(np.load("data/train.npz")); e = dict(np.load("data/eval.npz")); z = np.load("data/r8/pool_r6_rg.npz")
T0 = int(t["e_ts"].min()); D = 86400; rev = t["r_ev"]; rts = t["e_ts"][rev]; NU, NI = 54456, 50000; import os; K = int(os.environ.get('SVK', 48))
HL = np.diff(t["h_off"]); HU = np.repeat(t["e_user"], HL).astype(np.int64); HE = np.repeat(t["e_ts"], HL); HI = t["h_item"].astype(np.int64); HT = t["h_ts"]
def hclicks(C):
    """(user,item) clicks seen in histories of train events strictly before the cutoff (includes pre-window clicks), deduped on (u,i,ts)."""
    m = HE < C; k = np.unique(np.c_[HU[m], HI[m], HT[m]], axis=0); return k[:, 0], k[:, 1]
def emb(M):
    M = M.tocsr().astype(np.float32); M.data = np.log1p(M.data)
    idf = np.log(M.shape[0] / (1 + np.asarray((M > 0).sum(0)).ravel())).astype(np.float32); M = M @ sp.diags(idf)
    rn = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()) + 1e-6; M = sp.diags(1 / rn) @ M
    u, s, vt = svds(M, k=K); V = (vt.T * np.sqrt(s)).astype(np.float32); P = (M @ V)
    return V, P
def nrm(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
def cols(cut, users, items, evk, hoff, hitem):
    C = T0 + cut * D; m = (rts < C) & (rts >= T0 + START * D)
    Mi = sp.coo_matrix((np.ones(m.sum(), np.float32), (t["r_user"][m], t["r_item"][m])), shape=(NU, NI))
    mc = m & (t["r_click"] > 0)
    Mc = sp.coo_matrix((np.ones(mc.sum(), np.float32), (t["r_user"][mc], t["r_item"][mc])), shape=(NU, NI))
    out = {}
    hu_, hi_ = hclicks(C); Mh = sp.coo_matrix((np.ones(len(hu_), np.float32), (hu_, hi_)), shape=(NU, NI))
    MODES = os.environ.get("SVMODES", "imp,clk").split(",")
    for tag, M in (("imp", Mi), ("clk", Mc), ("hc", Mh), ("ihc", (Mi.tocsr() + Mh.tocsr()).tocoo())):
        if tag not in MODES: continue
        V, P = emb(M); Vn = nrm(V); vi = Vn[items]
        out[f"sv{tag}_u"] = (vi * nrm(P[users])).sum(1)
        u, inv = np.unique(evk, return_inverse=True); S = np.zeros((len(u), K), np.float32); np.add.at(S, inv, Vn[items])
        out[f"sv{tag}_slate"] = (vi * nrm(S[inv] - vi)).sum(1)
        H = np.add.reduceat(Vn[hitem], hoff[:-1].clip(max=len(hitem) - 1), axis=0) * (np.diff(hoff) > 0)[:, None] if len(hitem) else None
        out[f"sv{tag}_h"] = (vi * nrm(H[np.searchsorted(u, evk)] if False else H[inv])).sum(1)
        hl = np.diff(hoff); rk = (np.repeat(hoff[1:], hl) - 1 - np.arange(len(hitem))).astype(np.float32)  # 0 = most recent
        Hr = np.add.reduceat(Vn[hitem] * (0.7 ** rk)[:, None], hoff[:-1].clip(max=len(hitem) - 1), axis=0) * (hl > 0)[:, None]
        out[f"sv{tag}_hrw"] = (vi * nrm(Hr[inv])).sum(1)
        Hl = Vn[hitem[np.maximum(hoff[1:] - 1, 0)]] * (hl > 0)[:, None]
        out[f"sv{tag}_hlast"] = (vi * nrm(Hl[inv])).sum(1)
    return out
def hist(evs, off, items):
    hl = np.diff(off)[evs]; o = np.r_[0, np.cumsum(hl)]
    idx = np.concatenate([np.arange(off[x], off[x + 1]) for x in evs]); return o, items[idx]
for n, rows, cut in (("va", z["va_rowidx"], 4), ("d6", np.load("data/r8/d6/box5_d6_rows.npy"), 6)):
    if n not in SETS: continue
    evk = rev[rows]; evs = np.unique(evk); o, hi = hist(evs, t["h_off"], t["h_item"])
    for k, v in cols(cut, t["r_user"][rows], t["r_item"][rows], evk, o, hi).items(): np.save(f"fe2/cols/{k}{TAG}_{n}.npy", v.astype(np.float32))
    print(n, flush=True)
if "ev" not in SETS: sys.exit()
pos = np.searchsorted(np.sort(e["r_rowid"]), z["ev_rowid"]); oe = np.argsort(e["r_rowid"])[pos]; evk = e["r_ev"][oe]
evs = np.unique(evk); o, hi = hist(evs, e["h_off"], e["h_item"])
for k, v in cols(7, e["r_user"][oe], e["r_item"][oe], evk, o, hi).items(): np.save(f"fe2/cols/{k}{TAG}_ev.npy", v.astype(np.float32))
print("ev")
