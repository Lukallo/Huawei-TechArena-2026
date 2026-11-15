"""SASRec-LITE starter — a real sequence model to build on (Phase-2 submission).

This is a genuine self-attention sequence model (SASRec) over each user's click history, so it
captures the *momentum / direction* of a user's interests and clearly beats the non-sequential
heuristics (most-recent-click "anchor", choice models, popularity). But it is deliberately SMALL and
UNDER-TUNED, so there is obvious headroom for you:

  * tiny embedding (D=32), a single transformer block, a single attention head
  * short context window (last 10 clicks only)
  * few, fixed training epochs -- no LR schedule, no early-stopping / validation tuning
  * MOMENTUM ONLY -- it ignores the request's time-of-day x weekday context entirely
  * cold-start users get a RANDOM available item (intentionally dumb -- an easy win to improve)

Where to go from here (in rough order of expected payoff):
  1. Make it CONTEXT-AWARE: feed the time-of-day x weekday context of each click and of the request
     so the model can learn what a user wants in each context. This is the biggest lever.
  2. Longer context (MAXLEN), bigger D, more blocks/heads, a proper LR schedule + early stopping.
  3. A smarter cold-start than random (popularity, or content/catalog features).

Contract (participant README section 3 + DATA_FORMAT.md): predict(data_dir, batch_size) is a
generator; each yielded batch is a list of (rowid, itemID) string pairs -- exactly one recommendation
per x_pred.csv row, each rowid answered once, each itemID from this round's catalog.csv and available
at the row timestamp (valid_from <= timestamp < valid_to). Trains at predict time under a wall-clock
budget well inside the 240 s scoring limit. Standard torch/numpy/pandas; no shipped weights.
"""
import math, time, bisect, sys
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn

HERE = Path(__file__).resolve().parent                 # ZIP folder; load any weights relative to here
MAXLEN, D, HEADS, BLOCKS, DROP = 10, 32, 1, 1, 0.1     # small + short context on purpose
EPOCHS, SEED = 8, 0                                    # few fixed epochs
TOTAL_BUDGET_S, PRED_RESERVE_S = 200.0, 30.0            # whole run incl. load + predict; reserve for 400k-row prediction
TIME_BUDGET_S = TOTAL_BUDGET_S - PRED_RESERVE_S         # training deadline (relative to predict() start)


def predict(data_dir, batch_size=256):
    torch.manual_seed(SEED); np.random.seed(SEED)
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = Path(data_dir)
    fl = pd.read_parquet(data / "feedback_long.parquet") if (data / "feedback_long.parquet").exists()         else pd.read_csv(data / "feedback_long.csv")
    cat = pd.read_csv(data / "catalog.csv"); xp = pd.read_csv(data / "x_pred.csv", dtype={"rowid": str})

    items = sorted(set(fl.itemID) | set(cat.itemID)); iv = {it: i + 1 for i, it in enumerate(items)}
    V = len(items); PAD, START = 0, V + 1
    items_idx = pd.Index(items)
    fl_item = items_idx.get_indexer(fl.itemID.to_numpy()).astype(np.int64) + 1       # 1..V
    fl_ts = fl.timestamp.to_numpy().astype(np.int64); fl_clk = fl.clicked.to_numpy().astype(np.int64)
    ucodes, uniq_users = pd.factorize(pd.concat([fl.user_id, xp.user_id], ignore_index=True))
    fl_u = ucodes[:len(fl)].astype(np.int64); xp_u = ucodes[len(fl):].astype(np.int64)

    # ---- per-user click arrays, sorted by (user, timestamp), as one composite key ----
    cm = np.flatnonzero(fl_clk == 1)
    o = np.lexsort((fl_ts[cm], fl_u[cm])); cm = cm[o]
    ckey = (fl_u[cm] << 32) | fl_ts[cm]; citem = fl_item[cm]
    cat_items = cat.itemID.to_numpy(); vf = cat.valid_from.to_numpy(); vt = cat.valid_to.to_numpy()
    cat_vi_np = items_idx.get_indexer(cat_items).astype(np.int64) + 1
    # popularity (clicks) per catalogue item for cold start
    pop_all = np.bincount(fl_item[cm], minlength=V + 2)
    cat_pop = pop_all[cat_vi_np].astype(np.float64)
    warm_user = np.zeros(len(uniq_users), bool); warm_user[fl_u[cm]] = True

    def seq_for(u, ts):                                # vectorised: last MAXLEN-1 clicks strictly before ts
        n = len(u); k = np.searchsorted(ckey, (u << 32) | ts, side="left")
        ust = np.searchsorted(ckey, u << 32, side="left")
        lo = np.maximum(k - (MAXLEN - 1), ust); cnt = k - lo
        seq = np.zeros((n, MAXLEN), np.int64); seq[:, 0] = START
        for j in range(MAXLEN - 1):
            v = np.flatnonzero(j < cnt); seq[v, 1 + j] = citem[lo[v] + j]
        return seq, cnt + 1

    # ---- event-level training tensors (one row per impression event), vectorised ----
    ecode, _ = pd.factorize(fl.event_id)               # first-appearance order == groupby(sort=False) order
    ecode = ecode.astype(np.int64); E = int(ecode.max()) + 1
    order = np.argsort(ecode, kind="stable"); es = ecode[order]
    sizes = np.bincount(ecode, minlength=E); starts = np.cumsum(sizes) - sizes
    K = int(sizes.max()); pos = np.arange(len(es)) - starts[es]
    ITM = np.zeros((E, K), np.int64); LAB = np.zeros((E, K), np.float32); MSK = np.zeros((E, K), np.float32)
    ITM[es, pos] = fl_item[order]; LAB[es, pos] = fl_clk[order]; MSK[es, pos] = 1.0
    first = order[starts]
    SEQ, LN = seq_for(fl_u[first], fl_ts[first])
    SEQ, LN, ITM, LAB, MSK = (torch.tensor(x) for x in (SEQ, LN, ITM, LAB, MSK))
    print(f"[sasrec-lite] {E} events, {V} items, build {time.time()-t0:.1f}s", file=sys.stderr, flush=True)

    class SASRecLite(nn.Module):
        def __init__(s):
            super().__init__()
            s.item = nn.Embedding(V + 2, D, padding_idx=PAD); s.bias = nn.Embedding(V + 2, 1, padding_idx=PAD)
            s.pos = nn.Embedding(MAXLEN, D); s.drop = nn.Dropout(DROP)
            lyr = nn.TransformerEncoderLayer(D, HEADS, 2 * D, DROP, activation="gelu", batch_first=True, norm_first=True)
            s.enc = nn.TransformerEncoder(lyr, BLOCKS); s.ln = nn.LayerNorm(D)
            nn.init.normal_(s.item.weight, std=0.02); nn.init.normal_(s.pos.weight, std=0.02); nn.init.zeros_(s.bias.weight)
            with torch.no_grad(): s.item.weight[PAD].zero_()
        def h(s, seq, ln):
            B, L = seq.shape
            x = s.drop(s.item(seq) * math.sqrt(D) + s.pos(torch.arange(L, device=seq.device).expand(B, L)))
            m = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), 1)
            x = s.ln(s.enc(x, mask=m, src_key_padding_mask=(seq == PAD)))
            return x[torch.arange(B, device=seq.device), ln - 1, :]     # last-click (momentum) readout
        def score(s, h, it): return (h[:, None, :] * s.item(it)).sum(-1) + s.bias(it).squeeze(-1)

    model = SASRecLite().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    pw = torch.tensor([((LAB == 0) & (MSK > 0)).sum() / max((LAB == 1).sum(), 1)], device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
    idx = np.arange(E)
    for ep in range(1, EPOCHS + 1):                    # few fixed epochs; break if the budget runs out
        if time.time() - t0 > TIME_BUDGET_S: break
        model.train(); np.random.shuffle(idx)
        for s in range(0, E, 2048):
            if time.time() - t0 > TIME_BUDGET_S: break
            b = torch.as_tensor(idx[s:s + 2048])
            opt.zero_grad()
            m = MSK[b].to(dev)
            l = lossf(model.score(model.h(SEQ[b].to(dev), LN[b].to(dev)), ITM[b].to(dev)), LAB[b].to(dev))
            ((l * m).sum() / m.sum()).backward()
            opt.step()
        print(f"[sasrec-lite] epoch {ep} ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
    model.eval()
    print(f"[sasrec-lite] train done {time.time()-t0:.1f}s", file=sys.stderr, flush=True)

    cat_vi = torch.tensor(cat_vi_np, device=dev)
    with torch.no_grad(): cat_emb = model.item(cat_vi); cat_b = model.bias(cat_vi).squeeze(-1)
    pop_t = torch.tensor(cat_pop, device=dev, dtype=torch.float32)
    vf_t = torch.tensor(vf, device=dev); vt_t = torch.tensor(vt, device=dev)
    xts = xp.timestamp.to_numpy().astype(np.int64); N = len(xp)
    pick = np.zeros(N, np.int64)
    with torch.no_grad():
        for s in range(0, N, 4096):
            u = xp_u[s:s + 4096]; ts = xts[s:s + 4096]
            seq, ln = seq_for(u, ts)
            h = model.h(torch.as_tensor(seq, device=dev), torch.as_tensor(ln, device=dev))
            sc = h @ cat_emb.t() + cat_b
            tt = torch.as_tensor(ts, device=dev)[:, None]
            avail = (vf_t[None] <= tt) & (tt < vt_t[None])
            has = avail.any(1)
            warm = torch.as_tensor(warm_user[u], device=dev) & has
            # cold user -> most-clicked (feedback) catalogue item valid at row time
            sc = torch.where(warm[:, None], sc, pop_t[None].expand_as(sc))
            sc = torch.where(avail, sc, torch.full_like(sc, -1e30))
            p = sc.argmax(1); p = torch.where(has, p, torch.zeros_like(p))
            pick[s:s + 4096] = p.cpu().numpy()
    recs = dict(zip(xp.rowid.to_numpy()[::-1], cat_items[pick][::-1]))   # first occurrence wins
    print(f"[sasrec-lite] done {time.time()-t0:.1f}s", file=sys.stderr, flush=True)

    out, seen = [], set()
    for rid in xp.rowid:
        if rid in seen: continue
        seen.add(rid); out.append((str(rid), str(recs[rid])))
        if len(out) >= batch_size:
            yield out; out = []
    if out: yield out


if __name__ == "__main__":
    n = sum(len(b) for b in predict(sys.argv[1] if len(sys.argv) > 1 else "."))
    print("rows:", n)
