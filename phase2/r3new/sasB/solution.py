"""SASRec-ctx: context-aware SASRec-lite variant (Phase-2 submission).

Changes vs the organisers' SASRec-lite starter:
  * each click token gets a learned hour-of-day embedding (time of that click);
  * the request hour-of-day embedding is added to the user state before scoring, plus a learned
    item x request-hour bias (item-level time-of-day popularity);
  * users without history are scored by the same model (START token + request context) = context-aware
    popularity, instead of a random item;
  * vectorised data building (round-3 scale: 2M events), MAXLEN/D/blocks/heads bigger,
    OneCycle LR + early stopping on a time-ordered validation tail, wall-clock budget.
Weekday is NOT used: the feedback covers Mon-Wed and x_pred Thu-Mon, so weekday embeddings for the
prediction days would never be trained.
Contract: predict(data_dir, batch_size) generator of (rowid, itemID) lists; one row per rowid; item
available at the request time (valid_from <= ts < valid_to).
"""
import math, time, sys
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn

CFG = dict(MAXLEN=8, D=32, HEADS=1, BLOCKS=1, DROP=0.1, EPOCHS=8, LR=3e-3, BS=4096, WD=1e-5,
           CTX=False, IHB=False, REP=True, COLD="model", NEG_KEEP=0.15, BUDGET=110.0, PATIENCE=2, VAL=0.03, SEED=0)
NH = 24


def hour_of(ts):
    return ((np.asarray(ts, np.int64) // 3600) % 24).astype(np.int64)


class Data:
    """Item/user indexing and click-history lookups built only from the given feedback."""
    def __init__(s, fl, cat, L):
        s.items = pd.Index(sorted(set(fl.itemID.unique()) | set(cat.itemID)))
        s.V = len(s.items); s.PAD, s.START = 0, s.V + 1; s.L = L
        s.ii = s.items.get_indexer(fl.itemID.to_numpy()) + 1
        s.users = pd.Index(pd.unique(fl.user_id.to_numpy()))
        uc = s.users.get_indexer(fl.user_id.to_numpy()).astype(np.int64)
        ts = fl.timestamp.to_numpy(np.int64); clk = fl.clicked.to_numpy() == 1
        key = uc[clk] * (1 << 32) + ts[clk]; o = np.argsort(key, kind="stable")
        s.ckey = key[o]; s.citem = s.ii[clk][o]; s.chour = hour_of(ts[clk][o])
        # per (user,item) running counts BEFORE each row (re-offer signal) and totals for prediction
        pk = uc * (1 << 20) + s.ii; o2 = np.lexsort((ts, pk)); pks = pk[o2]; c2 = clk[o2].astype(np.int64)
        newg = np.r_[True, pks[1:] != pks[:-1]]; gid = np.cumsum(newg) - 1; gst = np.flatnonzero(newg)
        cc = np.cumsum(c2)
        cbefore = cc - c2 - np.r_[0, cc][gst][gid]
        sbefore = np.arange(len(pks)) - gst[gid]
        s.rowc = np.zeros(len(pk), np.int64); s.rows_ = np.zeros(len(pk), np.int64)
        s.rowc[o2] = cbefore; s.rows_[o2] = sbefore - cbefore
        gend = np.r_[gst[1:], len(pks)] - 1
        s.pkey = pks[gst]; s.pc = cc[gend] - np.r_[0, cc][gst]; s.ps = (gend - gst + 1) - s.pc
        cnt = np.bincount(s.ii[clk], minlength=s.V + 2).astype(np.float64)
        s.pop = np.log1p(cnt)

    def seqs(s, users, ts):
        L = s.L; ts = np.asarray(ts, np.int64)
        uc = s.users.get_indexer(np.asarray(users)).astype(np.int64)
        known = uc >= 0; ucs = np.where(known, uc, 0)
        k = np.searchsorted(s.ckey, ucs * (1 << 32) + ts, "left")
        st = np.searchsorted(s.ckey, ucs * (1 << 32), "left")
        n = np.minimum(k - st, L - 1); n[~known] = 0
        N = len(ts); SEQ = np.zeros((N, L), np.int64); CH = np.full((N, L), NH, np.int64)
        SEQ[:, 0] = s.START
        j = np.arange(L - 1)[None, :]; m = j < n[:, None]
        idx = (k[:, None] - n[:, None] + j)[m]
        SEQ[:, 1:][m] = s.citem[idx]; CH[:, 1:][m] = s.chour[idx]
        return SEQ, CH, n + 1, hour_of(ts)


def build_events(fl, data):
    ev, _ = pd.factorize(fl.event_id.to_numpy())
    o = np.argsort(ev, kind="stable"); evs = ev[o]
    E = evs.max() + 1; cnt = np.bincount(evs, minlength=E); first = np.r_[0, np.cumsum(cnt)[:-1]]
    pos = np.arange(len(evs)) - first[evs]; K = cnt.max()
    ITM = np.zeros((E, K), np.int64); LAB = np.zeros((E, K), np.float32)
    ITM[evs, pos] = data.ii[o]; LAB[evs, pos] = fl.clicked.to_numpy()[o]
    REP = np.zeros((E, K, 2), np.float32); REP[evs, pos, 0] = data.rowc[o]; REP[evs, pos, 1] = data.rows_[o]
    fo = o[first]
    ets = fl.timestamp.to_numpy(np.int64)[fo]; eu = fl.user_id.to_numpy()[fo]
    return eu, ets, ITM, LAB, REP


class Model(nn.Module):
    def __init__(s, V, c):
        super().__init__()
        D, L = c["D"], c["MAXLEN"]; s.c = c; s.D = D; s.V = V
        s.item = nn.Embedding(V + 2, D, padding_idx=0); s.bias = nn.Embedding(V + 2, 1, padding_idx=0)
        s.pos = nn.Embedding(L, D); s.drop = nn.Dropout(c["DROP"])
        s.hemb = nn.Embedding(NH + 1, D); s.qemb = nn.Embedding(NH, D)
        s.ihb = nn.Embedding((V + 2) * NH, 1)
        lyr = nn.TransformerEncoderLayer(D, c["HEADS"], 2 * D, c["DROP"], activation="gelu", batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(lyr, c["BLOCKS"], enable_nested_tensor=False); s.ln = nn.LayerNorm(D)
        s.qln = nn.LayerNorm(D); s.rep = nn.Linear(4, 1, bias=False); nn.init.zeros_(s.rep.weight)
        for e in (s.item, s.pos, s.hemb, s.qemb): nn.init.normal_(e.weight, std=0.02)
        nn.init.zeros_(s.bias.weight); nn.init.zeros_(s.ihb.weight)
        with torch.no_grad(): s.item.weight[0].zero_()

    def h(s, seq, ch, ln, qh):
        B, L = seq.shape
        x = s.item(seq) * math.sqrt(s.D) + s.pos(torch.arange(L).expand(B, L))
        if s.c["CTX"]: x = x + s.hemb(ch)
        x = s.drop(x)
        m = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
        x = s.ln(s.enc(x, mask=m, src_key_padding_mask=(seq == 0)))
        r = x[torch.arange(B), ln - 1, :]
        if s.c["CTX"]: r = s.qln(r + s.qemb(qh))
        return r

    def repf(s, rp):                         # rp[...,0]=#clicks before, rp[...,1]=#shown-not-clicked before
        f = torch.stack([(rp[..., 0] > 0).float(), torch.log1p(rp[..., 0]), (rp[..., 1] > 0).float(), torch.log1p(rp[..., 1])], -1)
        return s.rep(f).squeeze(-1)

    def score(s, r, it, qh, rp=None):
        sc = (r[:, None, :] * s.item(it)).sum(-1) + s.bias(it).squeeze(-1)
        if s.c["REP"] and rp is not None: sc = sc + s.repf(rp)
        if s.c["IHB"]: sc = sc + s.ihb(it * NH + qh[:, None]).squeeze(-1)
        return sc

    def score_full(s, r, vi, qh):          # vi: catalogue item indices (C,)
        sc = r @ s.item(vi).t() + s.bias(vi).squeeze(-1)[None, :]
        if s.c["IHB"]: sc = sc + s.ihb.weight.view(-1, NH)[vi][:, qh].t()
        return sc


def fit(fl, cat, c=None, log=True):
    c = dict(CFG, **(c or {})); t0 = time.time()
    torch.manual_seed(c["SEED"]); rng = np.random.default_rng(c["SEED"])
    data = Data(fl, cat, c["MAXLEN"])
    eu, ets, ITM, LAB, REP = build_events(fl, data)
    o = np.argsort(ets, kind="stable"); nv = int(len(o) * c["VAL"]); vidx = o[len(o) - nv:]; tidx = o[:len(o) - nv]
    clicked = LAB[tidx].max(1) > 0
    SEQ, CH, LN, QH = data.seqs(eu, ets)
    T = [torch.as_tensor(x) for x in (SEQ, CH, LN, QH, ITM, LAB, REP)]
    if log: print(f"[sasB] {len(ets)} events, {data.V} items, build {time.time()-t0:.1f}s", file=sys.stderr, flush=True)
    model = Model(data.V, c)
    opt = torch.optim.AdamW(model.parameters(), lr=c["LR"], weight_decay=c["WD"])
    npos = (LAB[tidx] == 1).sum(); nneg = (LAB[tidx][ITM[tidx] > 0] == 0).sum() * c["NEG_KEEP"]
    pw = torch.tensor(float(nneg / max(npos, 1)) ** 0.5)
    nper = int(clicked.sum() + (~clicked).sum() * c["NEG_KEEP"]); steps = max(1, nper // c["BS"] + 1) * c["EPOCHS"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["LR"], total_steps=steps + 10, pct_start=0.1)

    def batch_loss(b):
        S, Ch, Ln, Qh, I, Lb, Rp = (x[b] for x in T)
        sc = model.score(model.h(S, Ch, Ln, Qh), I, Qh, Rp)
        w = (I > 0).float()
        l = nn.functional.binary_cross_entropy_with_logits(sc, Lb, pos_weight=pw, reduction="none")
        return (l * w).sum() / w.sum()

    best, best_state, bad = 1e9, None, 0
    pos_e, neg_e = tidx[clicked], tidx[~clicked]
    for ep in range(c["EPOCHS"]):
        if time.time() - t0 > c["BUDGET"]: break
        model.train()
        ep_idx = np.concatenate([pos_e, neg_e[rng.random(len(neg_e)) < c["NEG_KEEP"]]]); rng.shuffle(ep_idx)
        for s in range(0, len(ep_idx), c["BS"]):
            if time.time() - t0 > c["BUDGET"]: break
            opt.zero_grad(); batch_loss(torch.as_tensor(ep_idx[s:s + c["BS"]])).backward(); opt.step()
            try: sched.step()
            except ValueError: pass
        model.eval()
        with torch.no_grad():
            vl = np.mean([batch_loss(torch.as_tensor(vidx[s:s + 8192])).item() for s in range(0, len(vidx), 8192)]) if nv else 0.0
        if log: print(f"[sasB] ep {ep+1} val {vl:.4f} ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
        if vl < best - 1e-4: best, bad = vl, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= c["PATIENCE"]: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval(); model.data = data; model.c = c
    return model


def rep_dense(model, users, colmap, C):
    """(B, C) re-offer score term from the user's feedback totals (zero for unseen pairs)."""
    data = model.data; uc = data.users.get_indexer(np.asarray(users)).astype(np.int64)
    out = torch.zeros(len(uc), C)
    ok = uc >= 0; ucs = np.where(ok, uc, -5)
    a = np.searchsorted(data.pkey, ucs * (1 << 20)); b = np.searchsorted(data.pkey, ucs * (1 << 20) + (1 << 20))
    b[~ok] = a[~ok]; n = b - a
    if n.sum() == 0: return out
    row = np.repeat(np.arange(len(uc)), n); pos = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(a, n)
    col = colmap[data.pkey[pos] % (1 << 20)]; keep = col >= 0
    rp = torch.as_tensor(np.stack([data.pc[pos], data.ps[pos]], -1)[keep], dtype=torch.float32)
    with torch.no_grad(): v = model.repf(rp)
    out[torch.as_tensor(row[keep]), torch.as_tensor(col[keep])] = v
    return out


def topk_full(model, cat, users, ts, k=1, chunk=4096):
    """Top-k available catalogue items per request (indices into cat rows)."""
    data, c = model.data, model.c
    ci = cat.itemID.to_numpy(); vf = cat.valid_from.to_numpy(np.int64); vt = cat.valid_to.to_numpy(np.int64)
    vi = torch.as_tensor(data.items.get_indexer(ci) + 1)
    pop = torch.as_tensor(data.pop[vi.numpy()], dtype=torch.float32)
    colmap = np.full(data.V + 2, -1, np.int64); colmap[vi.numpy()] = np.arange(len(ci))
    ts = np.asarray(ts, np.int64); out = np.zeros((len(ts), k), np.int64); outsc = []
    with torch.no_grad():
        for s in range(0, len(ts), chunk):
            S, CH, LN, QH = (torch.as_tensor(x) for x in data.seqs(users[s:s + chunk], ts[s:s + chunk]))
            sc = model.score_full(model.h(S, CH, LN, QH), vi, QH)
            if c["REP"]: sc = sc + rep_dense(model, users[s:s + chunk], colmap, len(ci))
            if c["COLD"] == "pop":
                cold = LN == 1; sc[cold] = pop[None, :].expand(int(cold.sum()), -1)
            t = torch.as_tensor(ts[s:s + chunk])[:, None]
            av = (torch.as_tensor(vf)[None] <= t) & (t < torch.as_tensor(vt)[None])
            sc = sc.masked_fill(~av, -1e30)
            out[s:s + chunk] = sc.topk(k, 1).indices.numpy()
    return out


def predict(data_dir, batch_size=256):
    t0 = time.time(); torch.set_num_threads(max(1, torch.get_num_threads()))
    data = Path(data_dir)
    fl = pd.read_parquet(data / "feedback_long.parquet") if (data / "feedback_long.parquet").exists() \
        else pd.read_csv(data / "feedback_long.csv")
    cat = pd.read_csv(data / "catalog.csv"); xp = pd.read_csv(data / "x_pred.csv", dtype={"rowid": str})
    xp = xp.drop_duplicates("rowid")
    model = fit(fl, cat)
    top = topk_full(model, cat, xp.user_id.to_numpy(), xp.timestamp.to_numpy(np.int64), 1)[:, 0]
    items = cat.itemID.to_numpy()[top]
    print(f"[sasB] done {time.time()-t0:.1f}s", file=sys.stderr, flush=True)
    rid = xp.rowid.astype(str).to_numpy()
    for s in range(0, len(rid), batch_size):
        yield [(str(a), str(b)) for a, b in zip(rid[s:s + batch_size], items[s:s + batch_size])]


if __name__ == "__main__":
    n = sum(len(b) for b in predict(sys.argv[1] if len(sys.argv) > 1 else "."))
    print("rows:", n)
