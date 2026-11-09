#!/usr/bin/env python3
"""QUEUE/laptop (c), box1 3 Nov: "rggen on G6": a generative-style 11-way choice head (10 candidates + no click, as
Russ-YANG's gen head) whose per-candidate utility is a small MLP over [gen_dot, gen_p, 35 G6 columns]. Trained on the rg4
training frames (day + first targets at score - 1/2/3 days; features of each frame built strictly before its cutoff),
scored on the scored frame (val_0 / eval_0). Output parquet rowid, pred = P(click) for that candidate.
  python box/rggen_g6.py val|submit SEED
"""
import sys

import numpy as np
import polars as pl
import torch
import torch.nn as nn

FEAT = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/data/feat"
mode, seed = sys.argv[1], int(sys.argv[2]); DAY = 86400; score = 1737676800 if mode == "val" else 1737936000
torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(8)


def frame(c, t, e):
    f = pl.read_parquet(f"{FEAT}/rg4_{c}_{t}_{e}.parquet", columns=["rowid", "event", "clicked"])
    f = f.join(pl.read_parquet(f"{FEAT}/gen_{c}.parquet", columns=["rowid", "gen_dot", "gen_p"]), on="rowid", how="left")
    f = f.join(pl.read_parquet(f"{FEAT}/rgg6_{c}_{t}_{e}.parquet"), on="rowid", how="left").sort("event", "rowid")
    cnt = f.group_by("event").len(); keep = cnt.filter(pl.col("len") == 10)["event"]
    f = f.filter(pl.col("event").is_in(keep))
    cols = [x for x in f.columns if x not in ("rowid", "event", "clicked")]
    X = np.nan_to_num(f.select(cols).to_numpy().astype(np.float32)).reshape(-1, 10, len(cols))
    y = f["clicked"].fill_null(0).to_numpy().reshape(-1, 10)
    return X, y, f["rowid"].to_numpy(), cols


tr = [frame(score - k * DAY, t, score) for t in ("day", "first") for k in (3, 2, 1)]
Xtr = np.concatenate([a[0] for a in tr]); ytr = np.concatenate([a[1] for a in tr]); cols = tr[0][3]
te_t = "val" if mode == "val" else "eval"; Xte, yte, rid_te, _ = frame(score, te_t, 0)
mu = Xtr.reshape(-1, Xtr.shape[2]).mean(0); sd = Xtr.reshape(-1, Xtr.shape[2]).std(0) + 1e-6
Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
pos = np.where(ytr.max(1) == 1, ytr.argmax(1), 10)
net = nn.Sequential(nn.Linear(len(cols), 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
c0 = nn.Parameter(torch.zeros(1)); opt = torch.optim.AdamW(list(net.parameters()) + [c0], lr=2e-3, weight_decay=1e-5)
Xt = torch.from_numpy(Xtr); P = torch.from_numpy(pos)
for ep in range(6):
    perm = torch.randperm(len(Xt)); tot = 0.0
    for s in range(0, len(Xt), 4096):
        i = perm[s:s + 4096]; z = net(Xt[i]).squeeze(-1); z = torch.cat([z, c0.expand(len(i), 1)], 1)
        loss = nn.functional.cross_entropy(z, P[i]); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(i)
    print(f"epoch {ep}: loss {tot / len(Xt):.4f}", flush=True)
with torch.no_grad():
    z = net(torch.from_numpy(Xte)).squeeze(-1); z = torch.cat([z, c0.expand(len(z), 1)], 1)
    p = torch.softmax(z, 1)[:, :10].numpy().reshape(-1)
if mode == "val":
    from sklearn.metrics import roc_auc_score
    print(f"val AUC {roc_auc_score(yte.reshape(-1), p):.5f}", flush=True)
out = f"{FEAT}/rggeng6_{mode}_s{seed}.parquet"
pl.DataFrame({"rowid": rid_te, "pred": p}).write_parquet(out); print("wrote", out)
