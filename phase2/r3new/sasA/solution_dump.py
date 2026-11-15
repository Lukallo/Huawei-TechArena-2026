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
EPOCHS, TIME_BUDGET_S, SEED = 8, 180.0, 0              # few fixed epochs; budget stays within 240 s


def predict(data_dir, batch_size=256):
    torch.manual_seed(SEED); np.random.seed(SEED)
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = Path(data_dir)
    fl = pd.read_parquet(data / "feedback_long.parquet") if (data / "feedback_long.parquet").exists() \
        else pd.read_csv(data / "feedback_long.csv")
    cat = pd.read_csv(data / "catalog.csv"); xp = pd.read_csv(data / "x_pred.csv", dtype={"rowid": str})

    items = sorted(set(fl.itemID) | set(cat.itemID)); iv = {it: i + 1 for i, it in enumerate(items)}
    V = len(items); PAD, START = 0, V + 1
    clk = fl[fl.clicked == 1].sort_values(["user_id", "timestamp"])
    uclk = {u: [iv[i] for i in g.itemID] for u, g in clk.groupby("user_id", sort=False)}
    utss = {u: g.timestamp.to_numpy() for u, g in clk.groupby("user_id", sort=False)}
    cat_items = cat.itemID.to_numpy(); vf = cat.valid_from.to_numpy(); vt = cat.valid_to.to_numpy()
    rng = np.random.default_rng(SEED)

    def seq_for(u, ts):                                # last MAXLEN-1 clicks strictly before ts
        s = [START]
        if u in uclk:
            k = bisect.bisect_left(utss[u], ts); s += uclk[u][max(0, k - (MAXLEN - 1)):k]
        n = len(s); return s + [PAD] * (MAXLEN - n), n

    # ---- event-level training tensors (one row per impression event) ----
    rows = [(g.user_id.iloc[0], int(g.timestamp.iloc[0]), [iv[i] for i in g.itemID], g.clicked.to_numpy())
            for _, g in fl.groupby("event_id", sort=False)]
    E = len(rows); K = max(len(r[2]) for r in rows)   # [sasA] slates can be <K items
    SEQ = np.zeros((E, MAXLEN), np.int64); LN = np.zeros(E, np.int64)
    ITM = np.zeros((E, K), np.int64); LAB = np.zeros((E, K), np.float32); MSK = np.zeros((E, K), np.float32)
    for e, (u, ts, its, cl) in enumerate(rows):
        SEQ[e], LN[e] = seq_for(u, ts); n_ = len(its); ITM[e, :n_] = its; LAB[e, :n_] = cl; MSK[e, :n_] = 1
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
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')
    idx = np.arange(E)
    for ep in range(1, EPOCHS + 1):                    # few fixed epochs; break if the budget runs out
        if time.time() - t0 > TIME_BUDGET_S: break
        model.train(); np.random.shuffle(idx)
        for s in range(0, E, 2048):
            if time.time() - t0 > TIME_BUDGET_S: break
            b = torch.as_tensor(idx[s:s + 2048])
            opt.zero_grad()
            mb = MSK[b].to(dev); ((lossf(model.score(model.h(SEQ[b].to(dev), LN[b].to(dev)), ITM[b].to(dev)), LAB[b].to(dev)) * mb).sum() / mb.sum()).backward()
            opt.step()
        print(f"[sasrec-lite] epoch {ep} ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
    model.eval()

    _pc = clk.itemID.value_counts(); pop = np.array([_pc.get(it, 0) for it in cat_items], dtype=np.float64)
    pop = pop - 1e-9 * np.arange(len(pop))   # deterministic tie-break
    cat_vi = torch.tensor([iv[it] for it in cat_items], device=dev)
    with torch.no_grad(): cat_emb = model.item(cat_vi); cat_b = model.bias(cat_vi).squeeze(-1)
    xr = list(xp.itertuples(index=False)); recs = {}; TOP = {}
    with torch.no_grad():
        for s in range(0, len(xr), 512):
            ch = xr[s:s + 512]; ff = [seq_for(r.user_id, int(r.timestamp)) for r in ch]
            h = model.h(torch.tensor([x[0] for x in ff], device=dev), torch.tensor([x[1] for x in ff], device=dev))
            sc = (h @ cat_emb.t() + cat_b).cpu().numpy()
            for j, r in enumerate(ch):
                avail = (vf <= r.timestamp) & (r.timestamp < vt)
                if r.user_id in uclk and avail.any():
                    row = sc[j].copy(); row[~avail] = -1e30; recs[r.rowid] = cat_items[row.argmax()]
                    TOP[r.rowid] = cat_items[np.argpartition(-row, 50)[:50]]
                else:                                  # cold user -> most-clicked feedback item valid at row time
                    ai = np.flatnonzero(avail)
                    if ai.size:
                        recs[r.rowid] = cat_items[ai[np.argmax(pop[ai])]]
                    else:
                        recs[r.rowid] = cat_items[int(np.argmax(pop))]
    print(f"[sasrec-lite] done {time.time()-t0:.1f}s", file=sys.stderr, flush=True)

    import pickle, os; pickle.dump(TOP, open(os.environ['SAS_TOP'], 'wb'))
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
