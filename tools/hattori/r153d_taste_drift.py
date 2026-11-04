#!/usr/bin/env python3
"""服部 R153d(box1 R153b/c の拡張):「古い嗜好と最近の嗜好の差」(嗜好の移り変わり)を列にして、FINAL + anti10 の上で ADD を試す。
box1_gridA.py と同じ材料(R25 の C4 アイテムベクトル、C4 より前のクリック:ウォームアップ履歴 + 学習期間のクリック、ラベルなし)と
同じゲート(house halves rng(0)、rep 0 = 半分 {0,1} が select、rep 1 = 半分 {2,3} が confirm、g は学習半分で格子探索、
confirm 半分のイベント単位ブートストラップ)を使う。

嗜好の推定(ユーザーごと、8 次元の単位ベクトル):
  std    = unit(Σ v_click)                                   (標準 Rocchio = gA5 の taste_r25)
  old_τ  = unit(Σ exp(+(C4 − t)/τ) v_click)                  (古いクリックほど重い = box1 の anti_τ)
  rec_τ  = unit(Σ exp(−(C4 − t)/τ) v_click)                  (最近のクリックほど重い = box1 の dec_τ)
列(τ ∈ {3, 5, 10, 20} 日、それぞれ):
  (1) anti{τ}      : box1 R153b と同じ「old_τ で作り直した gA5 合成」を、gA5 と anti10 に直交化した ADD 列。
                     加えて SWAP(FINAL の anti10 を anti{τ} に置き換え:base − 0.0175·anti10 + g·anti{τ})も出す。
  (2) driftcos{τ} [W] : cos(v_j, unit(rec_τ − old_τ))(候補が「最近の方向」に寄っているか)。イベント内で平均を引く。
  (3) angxt{τ}   [W] : angle(old_τ, rec_τ) × cos(v_j, std)(嗜好が動いたユーザーで taste の効きが変わるか)。
  (4) ang{τ}     [E] : angle(old_τ, rec_τ) そのもの(イベント平均、ユーザー単位の量)。
(2)〜(4) は gridA の column() で作る(W:イベント内で平均を引き、P5 のオフセットの within 部分に残差化 / E:イベント平均を
オフセットのイベント平均に残差化)。そのうえで全列を gA5 合成と anti10 列に直交化してから ADD する。

ベース(FINAL + anti10、pool va_rowidx 順):
  BASE=<path.npy>                 例:box3 の box3_FINALa10_va.npy(box-results-3)。既定は box/work/combo13/box3_FINALa10_va.npy
  BASE がなければ PROXY=1 で  B176 − 0.02·slateatt + 0.0175·anti10(jules と同じ代用)。SLATEATT=<slateatt の va npy> が必要。
  ANTI10=<anti10 の va npy>(既定 box/work/gridA/r153c_anti_10_add_va.npy、なければこのスクリプトで作り直す)
実行(リポジトリのルートで、box1 の環境):
  BASE=box/work/combo13/box3_FINALa10_va.npy python tools/hattori/r153d_taste_drift.py [NPROC]
出力:標準出力の表 + box/work/gridA/r153d_table.tsv + 各列の va(box/work/gridA/r153d_<name>_add_va.npy)。
ev 側(C7)はこのスクリプトでは作らない。confirm を通った列だけ、同じ式を C7 で作る(box1 の ev ビルダーで C4 → C7、V を c7 に)。
"""
import os, sys, numpy as np
NPROC = int(sys.argv[1]) if len(sys.argv) > 1 else 16
sys.path.insert(0, "box"); sys.argv = ["x"]
import box1_gridA as GA
from sklearn.metrics import roc_auc_score
from multiprocessing import Pool

C4 = GA.C4; unit = GA.unit; zs = GA.zs
V = unit(np.load("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64))
u, i = GA.u, GA.i; NU = GA.NU; cu, ci, ct = GA.cu, GA.ci, GA.ct
y, E, H = GA.y, GA.E, GA.halves
n = len(y)

def roc(w=None):
    S = np.zeros((NU, V.shape[1])); np.add.at(S, cu, V[ci] * (1.0 if w is None else w[:, None])); return S
age_d = (C4 - ct) / 86400.0
std = unit(roc())
TV = {"r25": (std[u] * V[i]).sum(1)}
OLD, REC = {}, {}
TAUS = (3.0, 5.0, 10.0, 20.0)
for tau in TAUS:
    OLD[tau] = unit(roc(w=np.exp(np.minimum(age_d / tau, 30))))
    REC[tau] = unit(roc(w=np.exp(-np.minimum(age_d / tau, 30))))
    TV[f"anti_{tau:g}"] = (OLD[tau][u] * V[i]).sum(1)

# gA5 合成(box1 R153b と同一の構成)
STK = [("i_lclk", "W", 0.025), ("u_lev", "W", 0.0175), ("u_hc", "E", -0.015)]
fixed = (-0.015) * GA.column("i_lastclk", "i_lastclk", "E") + 0.005 * GA.column("taste_b14", "h_len", "W")
def comp(tname):
    GA.Fz["_t"] = zs(TV[tname]); return fixed + sum(g * GA.column("_t", b, arm) for b, arm, g in STK)
gs0 = zs(comp("r25"))
def orth(c, Q):
    c = zs(c); beta = np.linalg.lstsq(Q, c, rcond=None)[0]; return zs(c - Q @ beta)

# anti10 列(FINAL + anti10 のベースに入っているもの)
a10_path = os.environ.get("ANTI10", "box/work/gridA/r153c_anti_10_add_va.npy")
if os.path.exists(a10_path):
    a10 = np.load(a10_path).ravel().astype(float); src = a10_path
else:
    a10 = orth(comp("anti_10"), gs0[:, None]); src = "rebuilt here (= R153b/c anti_10 ADD column)"
print(f"anti10 column: {src}; corr with rebuilt {np.corrcoef(a10, orth(comp('anti_10'), gs0[:, None]))[0, 1]:.6f}", flush=True)

# ベース
bp = os.environ.get("BASE", "box/work/combo13/box3_FINALa10_va.npy")
if os.path.exists(bp):
    B = np.load(bp).ravel().astype(float); print(f"BASE {bp}", flush=True)
elif os.environ.get("PROXY") == "1":
    B176 = np.load("box/work/combo13/box3_B176_va.npy").ravel().astype(float)
    sa = np.load(os.environ["SLATEATT"]).ravel().astype(float)
    B = B176 - 0.02 * zs(sa) + 0.0175 * a10; print("BASE = PROXY B176 - 0.02 slateatt + 0.0175 anti10", flush=True)
else:
    sys.exit(f"no BASE at {bp}: set BASE=<FINAL+anti10 va npy> or PROXY=1 SLATEATT=<npy>")
assert len(B) == n

# 列を作る
GA.Fz["_one"] = np.ones(n)
COLS = {}
Q = np.column_stack([gs0, a10])
for tau in TAUS:
    t = f"{tau:g}"
    # anti10 はベースに入っているので、anti10 自身に直交化すると 0 になる → gA5 だけに直交化(= anti10 の g を増やすべきかの確認)
    COLS[f"anti{t}"] = orth(comp(f"anti_{tau:g}"), gs0[:, None] if tau == 10.0 else Q)
    d = unit(REC[tau] - OLD[tau])                                   # 最近 − 古い の向き(動いていないユーザーは 0)
    GA.Fz["_x"] = zs((d[u] * V[i]).sum(1))
    COLS[f"driftcos{t}_W"] = orth(GA.column("_x", "_one", "W"), Q)
    ang = np.arccos(np.clip((OLD[tau] * REC[tau]).sum(1), -1, 1))   # ユーザーごとの角度(ラジアン)
    GA.Fz["_ang"] = zs(ang[u])
    COLS[f"angxt{t}_W"] = orth(GA.column("_ang", "taste_r25", "W"), Q)
    COLS[f"ang{t}_E"] = orth(GA.column("_ang", "_one", "E"), Q)
RAW = {f"anti{tau:g}": orth(comp(f"anti_{tau:g}"), gs0[:, None]) for tau in TAUS}   # SWAP 用(anti10 に直交化しない版)
print("columns:", list(COLS), flush=True)
print("corr with anti10:", {k: round(float(np.corrcoef(v, a10)[0, 1]), 3) for k, v in COLS.items()}, flush=True)

GADD = np.round(np.arange(-0.04, 0.04001, 0.0025), 4)
GSW = np.round(np.arange(-0.01, 0.0501, 0.0025), 4)
Bm = B - 0.0175 * a10   # SWAP 用:anti10 を抜いたベース(FINAL の anti10 の g = 0.0175)

def ev(name):
    c = COLS[name]; out = []
    for rp in range(2):
        for side in (0, 1):
            tr = H[rp] if side == 0 else ~H[rp]; te = ~tr; b0 = roc_auc_score(y[te], B[te])
            ga = max(GADD, key=lambda g: roc_auc_score(y[tr], B[tr] + g * c[tr])); ad = roc_auc_score(y[te], B[te] + ga * c[te]) - b0
            sw = gs = np.nan
            if name.startswith("anti"):
                raw = RAW[name]   # SWAP は anti10 に直交化しない版で置き換える
                gs = max(GSW, key=lambda g: roc_auc_score(y[tr], Bm[tr] + g * raw[tr])); sw = roc_auc_score(y[te], Bm[te] + gs * raw[te]) - b0
            out.append((ga, ad, gs, sw))
    return name, out

def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
g_ = np.random.default_rng(1); Wb = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]

if __name__ == "__main__":
    with Pool(min(NPROC, len(COLS))) as p: res = p.map(ev, list(COLS))
    rows = []
    day = (GA.te - C4) // 86400
    for name, out in res:
        ad = np.array([o[1] for o in out]); ga = [float(o[0]) for o in out]
        c = COLS[name]
        st_ = B.copy(); st_[~H[1]] = (B + out[2][0] * c)[~H[1]]; st_[H[1]] = (B + out[3][0] * c)[H[1]]   # confirm 半分をつないだ予測
        ds = np.array([wauc(st_, w) - wauc(B, w) for w in Wb])
        dd = [float(round((roc_auc_score(y[day == dv], st_[day == dv]) - roc_auc_score(y[day == dv], B[day == dv])) * 1e5, 1)) for dv in range(3)]
        P = (ds > 0).mean(); p10 = np.percentile(ds, 10)
        ok = (ad[2] > 0) and (ad[3] > 0) and P >= 0.85
        line = (f"{name:14s} ADD g {ga} d {np.round(ad * 1e5, 1)}e-5 sel {ad[:2].mean():+.6f} con {ad[2:].mean():+.6f} "
                f"P {P:.3f} p10 {p10:+.6f} perday {dd}e-5 {'PASS' if ok else '-'}")
        if name.startswith("anti"):
            sw = np.array([o[3] for o in out]); line += f" | SWAP(anti10->{name}) g {[float(o[2]) for o in out]} d {np.round(sw * 1e5, 1)}e-5 con {sw[2:].mean():+.6f}"
        print(line, flush=True)
        np.save(f"box/work/gridA/r153d_{name}_add_va.npy", c.astype(np.float32))
        rows.append((name, ad[:2].mean(), ad[2:].mean(), *ad, P, p10, *dd, int(ok)))
    with open("box/work/gridA/r153d_table.tsv", "w") as f:
        f.write("col\tsel\tcon\td0\td1\td2\td3\tP_conf\tp10\tday4\tday5\tday6\tpass\n")
        for r in rows: f.write("\t".join(str(x) if isinstance(x, str) else f"{x:.6g}" for x in r) + "\n")
    print("WROTE box/work/gridA/r153d_table.tsv", flush=True)
