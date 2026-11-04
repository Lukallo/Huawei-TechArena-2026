#!/usr/bin/env python3
"""osprey R84: listwise 11-way slate net (the J26 / r5b_slatenet_expo features-only recipe: per-candidate feature MLP -> 2-layer
self-attention ACROSS the 10 candidates -> head2(z, tok) + a pooled no-click utility, 11-way softmax NLL) on the Russ-YANG rg
frames (rgxg6 = rg features + rgx + G6), the inputs that carry best to the board but have only been fed to LightGBM.
  FRAMES=<dir with rgxg6_<c>_{day,first}_1737676800.parquet and rgxg6_1737676800_val_0.parquet> SEED=s EPOCHS=8 \
    python box/osprey_r84.py   -> <OUT>/r84_val_seed<s>.npy in POOL va_rowidx order (+ AUC vs the pool labels)
Rows: each frame's events of exactly 10 rows (as box/rggen_g6.py); features = every numeric column except rowid / event / clicked
(and any label-like column), signed-log1p + z-score from the TRAINING frames, clipped to +-5, NaN -> 0 (+ a missing flag per col).
"""
import glob
import os
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
F = os.environ["FRAMES"]; SEED = int(os.environ.get("SEED", 0)); EPOCHS = int(os.environ.get("EPOCHS", 8)); OUT = os.environ.get("OUT", F)
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(int(os.environ.get("N_THREADS", 20)))
MODE = os.environ.get("MODE", "val"); SC = {"val": "1737676800", "d6": "1737849600"}.get(MODE, "1737936000")   # box2: d6 control (R84d PLR d6 leg)   # final: score frame = the eval events
VAL = f"{F}/score_{SC}_val_0.parquet" if MODE in ("val", "d6") else f"{F}/score_{SC}_eval_0.parquet"
TRS = sorted(set(glob.glob(f"{F}/train_*_day_{SC}.parquet") + glob.glob(f"{F}/train_*_first_{SC}.parquet")))
assert TRS and os.path.exists(VAL), (TRS, VAL)
if MODE == "d6":   # mia 09:48 (1): exactly the 6 pre-registered frames (C3 / C4 / C5 x {day, first}), every cut < C6
    assert len(TRS) == 6, f"d6 expects 6 train frames, found {len(TRS)}: {TRS}"
    _cuts = sorted({int(os.path.basename(p).split("_")[1]) for p in TRS})
    assert _cuts == [1737590400, 1737676800, 1737763200] and all(c < 1737849600 for c in _cuts), _cuts
DROP = {"rowid", "event", "user", "clicked", "label", "y", "target"}


def load(p, cols=None):
    d = pl.read_parquet(p).sort("event", "rowid") if "event" in pl.read_parquet_schema(p) else None
    cnt = d.group_by("event").len(); d = d.filter(pl.col("event").is_in(cnt.filter(pl.col("len") == 10)["event"])).sort("event", "rowid")
    if cols is None:
        cols = [c for c, t in d.schema.items() if c not in DROP and t.is_numeric()]
    X = d.select([pl.col(c).cast(pl.Float32) for c in cols]).to_numpy()
    return d["rowid"].cast(pl.String).to_numpy(), d["clicked"].fill_null(0).to_numpy().astype(np.int8), X, cols


parts = [load(p) for p in TRS]; cols = parts[0][3]
parts = [parts[0]] + [load(p, cols) for p in TRS[1:]]
Xtr = np.concatenate([p[2] for p in parts]); ytr = np.concatenate([p[1] for p in parts])
rv, yv, Xv, _ = load(VAL, cols)
say(f"train frames {len(TRS)}: {len(ytr) // 10:,} events, {len(cols)} cols; val {len(yv) // 10:,} events")
tf = lambda a: np.sign(a) * np.log1p(np.abs(a))
miss_tr, miss_v = np.isnan(Xtr), np.isnan(Xv)
if os.environ.get("TRANSFORM") == "rankgauss":   # R84b: per-column quantile -> standard normal, fitted on the training frames
    from scipy.special import erfinv
    Xtr, Xv = np.nan_to_num(Xtr), np.nan_to_num(Xv); qs = np.linspace(0, 1, 1001); zq = np.sqrt(2) * erfinv(np.clip(2 * qs - 1, -0.999, 0.999))
    for j in range(Xtr.shape[1]):
        q = np.quantile(Xtr[::7, j], qs); q, ui = np.unique(q, return_index=True)
        if len(q) < 2:
            Xtr[:, j] = 0; Xv[:, j] = 0; continue
        Xtr[:, j] = np.interp(Xtr[:, j], q, zq[ui]); Xv[:, j] = np.interp(Xv[:, j], q, zq[ui])
    say("rank-gauss transform done")
else:
    Xtr, Xv = tf(np.nan_to_num(Xtr)), tf(np.nan_to_num(Xv))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = np.clip((Xtr - mu) / sd, -5, 5); Xv = np.clip((Xv - mu) / sd, -5, 5)
mc = miss_tr.any(0)
Xtr = np.hstack([Xtr, miss_tr[:, mc]]).astype(np.float16); Xv = np.hstack([Xv, miss_v[:, mc]]).astype(np.float16)
nf = Xtr.shape[1]; say(f"features {nf} (+{int(mc.sum())} missing flags)")
Xtr_t = torch.from_numpy(Xtr.reshape(-1, 10, nf)); Xv_t = torch.from_numpy(Xv.reshape(-1, 10, nf))
Ytr = ytr.reshape(-1, 10); tgt = torch.from_numpy(np.where(Ytr.sum(1) > 0, Ytr.argmax(1), 10).astype(np.int64))


class Net(nn.Module):
    def __init__(self, nf, d=int(os.environ.get("D", 64)), dr=0.1):
        super().__init__()
        lay = lambda: nn.TransformerEncoderLayer(d, 4, 4 * d, dr, batch_first=True, norm_first=True)
        self.feat = nn.Sequential(nn.Linear(nf, 256), nn.GELU(), nn.Dropout(dr), nn.Linear(256, d))
        self.slate = nn.TransformerEncoder(lay(), 2)
        self.head = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))
        self.nc = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        tok = self.feat(x.float()); z = tok if os.environ.get("NOATT") else self.slate(tok)   # R84b NOATT=1: no cross-candidate attention
        out = self.head(torch.cat([z, tok], -1)).squeeze(-1)
        return torch.cat([out, self.nc(torch.cat([z.mean(1), z.max(1).values], -1))], 1)


def predict(m, X, bs=4096):
    m.eval(); o = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            o.append(torch.softmax(m(X[s:s + bs]), 1)[:, :10].numpy())
    return np.concatenate(o).ravel()


m = Net(nf); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); n = len(Xtr_t); bs = 512
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * ((n + bs - 1) // bs), pct_start=0.1)
for ep in range(EPOCHS):
    m.train(); perm = torch.randperm(n); tot = 0.0; te = time.time()
    for s in range(0, n, bs):
        i = perm[s:s + bs]; loss = nn.functional.cross_entropy(m(Xtr_t[i]), tgt[i])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item() * len(i)
    if MODE in ("val", "d6") or ep == EPOCHS - 1:
        pv = predict(m, Xv_t); np.save(f"{OUT}/r84{os.environ.get('VARIANT', '')}_frame{MODE}_seed{SEED}.npy", pv)
    say(f"epoch {ep + 1}/{EPOCHS} loss {tot / n:.5f} ({time.time() - te:.0f}s)" + (f"  frame-val AUC {roc_auc_score(yv, pv):.5f}" if MODE in ("val", "d6") else ""))
if MODE == "final":   # eval rowid order (data/eval.npz r_rowid), Rev = arange
    rid = np.load("data/eval.npz")["r_rowid"].astype(str)
    pe = pl.DataFrame({"rowid": rid}).join(pl.DataFrame({"rowid": rv.astype(str), "pred": pv}), on="rowid", how="left")["pred"].to_numpy().astype(float)
    me = np.isnan(pe).mean(); say(f"eval rows matched {1 - me:.5f}"); assert me < 1e-3
    pe = np.where(np.isnan(pe), np.nanmedian(pe), pe); np.save(f"{OUT}/r84{os.environ.get('VARIANT', '')}_ev_seed{SEED}.npy", pe); np.save(f"{OUT}/r84_Rev.npy", np.arange(len(rid)))
    print("R84_FINAL_DONE"); raise SystemExit
# map to the pool val rows (as box/drivers/j24.sh: train.csv rowid[va_rowidx])
P = np.load("adx/pool_rg/pool_r6_rg.npz")
rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy()
D6R = np.load("/home/dcvetkovic/work/perftest/combo_in/box5_d6_rows.npy") if MODE == "d6" else None
if MODE == "d6":   # mia 09:48 (2): pinned d6 rows, in [C6, C7), and train.csv row order == train.npz row order
    import hashlib
    assert hashlib.md5(open("/home/dcvetkovic/work/perftest/combo_in/box5_d6_rows.npy", "rb").read()).hexdigest().startswith("dec258b6"), "box5_d6_rows md5"
    _T = np.load("data/train.npz"); _ts = _T["e_ts"][_T["r_ev"]]
    assert ((_ts[D6R] >= 1737849600) & (_ts[D6R] < 1737936000)).all(), "d6 rows outside [C6, C7)"
    _csv = pl.scan_csv("train.csv").select("clicked", "timestamp").collect()
    assert len(_csv) == len(_T["r_click"]) and (_csv["clicked"].to_numpy() == _T["r_click"]).all() and (_csv["timestamp"].to_numpy() == _ts).all(), "train.csv row order != train.npz"
    say("d6 asserts passed: 6 frames (C3/C4/C5), D6R md5 dec258b6 in [C6, C7), train.csv rows == train.npz rows")
keys = (rid[D6R] if MODE == "d6" else rid[P["va_rowidx"]]).astype(str)
pp = pl.DataFrame({"rowid": keys}).join(pl.DataFrame({"rowid": rv.astype(str), "pred": pv}), on="rowid", how="left")["pred"].to_numpy().astype(float)
miss = np.isnan(pp).mean(); say(f"pool val rows matched {1 - miss:.4f}")
assert miss < 1e-3, "too many pool val rows missing from the frame"
pp = np.where(np.isnan(pp), np.nanmedian(pp), pp); say(f"filled {int(np.isnan(pp).sum() + round(miss * len(pp)))} missing pool rows (same-minute tie-breaks, as box5) with the median")
YY = np.load("data/train.npz")["r_click"][D6R] if MODE == "d6" else P["y_va"]
np.save(f"{OUT}/r84{os.environ.get('VARIANT', '')}_{'d6' if MODE == 'd6' else 'val'}_seed{SEED}.npy", pp); say(f"mapped {MODE} AUC {roc_auc_score(YY, pp):.5f}")
print("R84_DONE")
