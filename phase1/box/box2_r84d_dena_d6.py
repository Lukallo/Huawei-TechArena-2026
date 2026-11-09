#!/usr/bin/env python3
"""服部 R84d = osprey R84 + RecSys Challenge 2024 優勝(DeNA チーム ":D")の単体モデルの手 3 つ(環境変数で個別に ON):
  PLR=1      数値特徴の周期的(sinusoidal)埋め込み(DeNA は数値特徴に sinusoidal embedding;Gorishniy et al. 2022 の PLR):
             特徴 f の z 値 x_f -> [sin(2π c_fk x_f), cos(2π c_fk x_f)]_{k=1..PLR_K}(c_fk は学習、初期値 N(0, PLR_SIGMA²))
             -> 特徴ごとの Linear(2K -> PLR_E) + ReLU -> 全特徴を連結し、元の値(と欠損フラグ)も並べて -> 元と同じ MLP -> d。
             既定 PLR_K=8, PLR_E=8, PLR_SIGMA=0.3。元の feat MLP を置き換える。
  USAMP=k    1 エポックごとに、各ユーザーのイベントを最大 k 個だけ無作為に使う(DeNA:1 ユーザー 3 インプレッション / エポック、全体の約 25 %)。
             評価は「各ユーザーの最初のイベント 1 つ」なので、活動量の多いユーザーに偏った学習を評価に合わせる。
             エポックあたりのステップが減るので、EPOCHS を増やす(例:USAMP=3 なら EPOCHS=16)。
  LOSS=ce    元の 11 択 softmax NLL(既定)。
  LOSS=bce   候補ごとの独立なシグモイド BCE(DeNA の「token classification」)。出力 = sigmoid(候補ロジット)、no-click 頭は使わない。
  LOSS=mix   CE + BCE_W · BCE(softmax の取り分 p_j に対する BCE。BCE_W 既定 0.5)。全体 AUC(イベント間)の較正を直接押す。
出力名:r84d<VARIANT>_{val,frameval,ev}_seed<s>.npy(VARIANT 未指定なら PLR/USAMP/LOSS から自動で付ける)。
例(box、R84 と同じ FRAMES):
  FRAMES=<r84 frames> SEED=0 EPOCHS=8 PLR=1 python tools/hattori/r84d_dena.py
  FRAMES=<r84 frames> SEED=0 EPOCHS=16 USAMP=3 python tools/hattori/r84d_dena.py
  FRAMES=<r84 frames> SEED=0 EPOCHS=8 LOSS=mix python tools/hattori/r84d_dena.py
--- 以下は元の osprey R84 の説明 ---
osprey R84: listwise 11-way slate net (the J26 / r5b_slatenet_expo features-only recipe: per-candidate feature MLP -> 2-layer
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
PLR = os.environ.get("PLR") == "1"; USAMP = int(os.environ.get("USAMP", 0)); LOSS = os.environ.get("LOSS", "ce")
if not os.environ.get("VARIANT"):
    os.environ["VARIANT"] = "d" + ("_plr" if PLR else "") + (f"_us{USAMP}" if USAMP else "") + ("" if LOSS == "ce" else f"_{LOSS}")
MODE = os.environ.get("MODE", "val"); SC = {"val": "1737676800", "d6": "1737849600"}.get(MODE, "1737936000")   # box2: d6 = score cut C6 (R84d PLR d6 leg)   # final: score frame = the eval events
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
    return d["rowid"].cast(pl.String).to_numpy(), d["clicked"].fill_null(0).to_numpy().astype(np.int8), X, cols, d["user"].to_numpy() if "user" in d.columns else None


parts = [load(p) for p in TRS]; cols = parts[0][3]
parts = [parts[0]] + [load(p, cols) for p in TRS[1:]]
Xtr = np.concatenate([p[2] for p in parts]); ytr = np.concatenate([p[1] for p in parts])
rv, yv, Xv, _, _ = load(VAL, cols)
utr = None
if USAMP:
    assert all(p[4] is not None for p in parts), "USAMP needs a 'user' column in the training frames"
    utr = np.concatenate([p[4] for p in parts]).reshape(-1, 10)[:, 0]   # 1 イベント 1 ユーザー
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
mc = miss_tr.any(0); NRAW = Xtr.shape[1]
Xtr = np.hstack([Xtr, miss_tr[:, mc]]).astype(np.float16); Xv = np.hstack([Xv, miss_v[:, mc]]).astype(np.float16)
nf = Xtr.shape[1]; say(f"features {nf} (+{int(mc.sum())} missing flags)")
Xtr_t = torch.from_numpy(Xtr.reshape(-1, 10, nf)); Xv_t = torch.from_numpy(Xv.reshape(-1, 10, nf))
Ytr = ytr.reshape(-1, 10); tgt = torch.from_numpy(np.where(Ytr.sum(1) > 0, Ytr.argmax(1), 10).astype(np.int64))


class Net(nn.Module):
    def __init__(self, nf, d=int(os.environ.get("D", 64)), dr=0.1):
        super().__init__()
        lay = lambda: nn.TransformerEncoderLayer(d, 4, 4 * d, dr, batch_first=True, norm_first=True)
        if PLR:
            K, E, sg = int(os.environ.get("PLR_K", 8)), int(os.environ.get("PLR_E", 8)), float(os.environ.get("PLR_SIGMA", 0.3))
            self.c = nn.Parameter(torch.randn(NRAW, K) * sg)                       # 特徴ごとの周波数
            self.w1 = nn.Parameter(torch.randn(NRAW, 2 * K, E) / np.sqrt(2 * K))   # 特徴ごとの Linear(2K -> E)
            self.b1 = nn.Parameter(torch.zeros(NRAW, E))
            self.feat = nn.Sequential(nn.Linear(NRAW * E + nf, 256), nn.GELU(), nn.Dropout(dr), nn.Linear(256, d))   # 元の値も並べる(線形の経路)
        else:
            self.feat = nn.Sequential(nn.Linear(nf, 256), nn.GELU(), nn.Dropout(dr), nn.Linear(256, d))
        self.slate = nn.TransformerEncoder(lay(), 2)
        self.head = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))
        self.nc = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        x = x.float()
        if PLR:
            xr = x[..., :NRAW]; ang = 2 * np.pi * xr.unsqueeze(-1) * self.c        # (B, 10, F, K)
            pe = torch.cat([torch.sin(ang), torch.cos(ang)], -1)                     # (B, 10, F, 2K)
            h = torch.relu(torch.einsum("bsfk,fke->bsfe", pe, self.w1) + self.b1)   # (B, 10, F, E)
            x = torch.cat([h.flatten(-2), x], -1)
        tok = self.feat(x); z = tok if os.environ.get("NOATT") else self.slate(tok)   # R84b NOATT=1: no cross-candidate attention
        out = self.head(torch.cat([z, tok], -1)).squeeze(-1)
        return torch.cat([out, self.nc(torch.cat([z.mean(1), z.max(1).values], -1))], 1)


def predict(m, X, bs=4096):
    m.eval(); o = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            out = m(X[s:s + bs])
            o.append((torch.sigmoid(out[:, :10]) if LOSS == "bce" else torch.softmax(out, 1)[:, :10]).numpy())
    return np.concatenate(o).ravel()


m = Net(nf); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); n = len(Xtr_t); bs = 512
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * ((n + bs - 1) // bs), pct_start=0.1)
Ytr_t = torch.from_numpy(Ytr.astype(np.float32)); BW = float(os.environ.get("BCE_W", 0.5))
def epoch_idx():
    if not USAMP:
        return torch.randperm(n)
    r = np.random.random(n); o = np.lexsort((r, utr)); uo = utr[o]                # ユーザー内で無作為な順
    rank = np.arange(n) - np.searchsorted(uo, uo, "left")                       # ユーザー内の順位
    keep = o[rank < USAMP]; return torch.from_numpy(np.random.permutation(keep))
def lossf(out, i):
    if LOSS == "bce":
        return nn.functional.binary_cross_entropy_with_logits(out[:, :10], Ytr_t[i])
    ce = nn.functional.cross_entropy(out, tgt[i])
    if LOSS == "mix":
        p = torch.softmax(out, 1)[:, :10].clamp(1e-6, 1 - 1e-6)
        ce = ce + BW * nn.functional.binary_cross_entropy(p, Ytr_t[i])
    return ce
if USAMP:   # OneCycle の総ステップ数を、抽出後のイベント数に合わせる
    n_ep = len(epoch_idx()); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * ((n_ep + bs - 1) // bs) + 10, pct_start=0.1)
    say(f"USAMP={USAMP}: {n_ep:,} of {n:,} events per epoch ({n_ep / n:.1%})")
for ep in range(EPOCHS):
    m.train(); perm = epoch_idx(); tot = 0.0; te = time.time()
    for s in range(0, len(perm), bs):
        i = perm[s:s + bs]; loss = lossf(m(Xtr_t[i]), i)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item() * len(i)
    if MODE in ("val", "d6") or ep == EPOCHS - 1:
        pv = predict(m, Xv_t); np.save(f"{OUT}/r84{os.environ.get('VARIANT', '')}_frame{MODE}_seed{SEED}.npy", pv)
    say(f"epoch {ep + 1}/{EPOCHS} loss {tot / len(perm):.5f} ({time.time() - te:.0f}s)" + (f"  frame-val AUC {roc_auc_score(yv, pv):.5f}" if MODE in ("val", "d6") else ""))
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
