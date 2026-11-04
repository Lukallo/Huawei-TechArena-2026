# 服部:ユーザー側の敵対的検証と、f24 → jb015bu03 入れ替えの「証拠量の分位」別の分解。
# 使い方:python -I tools/hattori/user_side.py <data_dir> <file_dir>
#   <file_dir> に:pool/pool_r6_rg.npz(va_rowidx, y_va)、box2_PROBE_P5_va.npy、fm_f24_va.npy、magpie_f24jb015bu03_va.npy、
#                 magpie_d6_rows.npy、magpie_d6_f24.npy、magpie_d6_jb015bu03.npy
# (A) ユーザー側の特徴(カットオフ c 以前のデータだけ):log 累計イベント数、log 証拠量(c 以前のクリック数、ウォームアップ込み、重複除去)、
#     履歴長、ウォームアップの割合、前回イベントからの時間、遅延(c からの経過)、過去の has-click 率
#     → val / d6 / eval の 3 組の敵対的 AUC(LightGBM 5 分割)、val vs d6 分類器の eval への投影、特徴ごとの位置。
# (B) 入れ替えの分解:全体 AUC の変化 ΔAUC を各行に配分(正例 i の寄与 = 自分より下の負例数の変化 / 2PN、
#     負例 j の寄与 = 自分より上の正例数の変化 / 2PN、合計 = ΔAUC)し、証拠量の十分位(val の分位で区切る)ごとに合計。
#     評価期の期待値 = Σ_b(val の bin b の 1 イベントあたり寄与)× eval の bin b のイベント数 × (val の総イベント数 / eval の総イベント数)。
#     (i) P5 上の入れ替え:P5 − 0.07·f24 + g·jb015bu03(g は val 全体で AUC 最大、0.05〜0.12 の格子)
#     (ii) 単体どうし:jb015bu03 単体 − f24 単体(val と d6 の両方で、同じ分解)
import sys, os, numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

T0, DAY, NI = 1737331200, 86400, 50000
C4, C6, C7 = T0 + 4 * DAY, T0 + 6 * DAY, T0 + 7 * DAY
D, FD = sys.argv[1], sys.argv[2]
tr = np.load(f"{D}/train.npz"); ev = np.load(f"{D}/eval.npz")
ts, eu = tr["e_ts"], tr["e_user"].astype(np.int64)
NU = int(max(eu.max(), ev["e_user"].max())) + 1
r_ev = tr["r_ev"]; C_ev = np.zeros(len(ts)); np.maximum.at(C_ev, r_ev, tr["r_click"].astype(float))   # has-click per event

# クリックの一覧(重複除去):全イベントの履歴 + 学習期間のクリック(ts = イベント時刻)
def all_clicks():
    us, it, tt = [], [], []
    for Z in (tr, ev):
        hu = np.repeat(Z["e_user"].astype(np.int64), np.diff(Z["h_off"])); us.append(hu); it.append(Z["h_item"].astype(np.int64)); tt.append(Z["h_ts"])
    m = tr["r_click"] == 1
    us.append(tr["r_user"][m].astype(np.int64)); it.append(tr["r_item"][m].astype(np.int64)); tt.append(ts[r_ev[m]])
    u_, i_, t_ = np.concatenate(us), np.concatenate(it), np.concatenate(tt)
    key = np.unique(np.stack([u_, t_, i_], 1), axis=0)
    return key[:, 0], key[:, 1]
cl_u, cl_t = all_clicks()
print(f"unique clicks (history + train): {len(cl_u):,}", flush=True)

def ufeats(c, e_idx, Z):
    u = Z["e_user"][e_idx].astype(np.int64); e_ts = Z["e_ts"][e_idx]
    pe = ts < c
    nev = np.bincount(eu[pe], minlength=NU).astype(float)
    nclk = np.bincount(cl_u[cl_t < c], minlength=NU).astype(float)
    hc = (np.bincount(eu[pe], C_ev[pe], minlength=NU) + 0.63 * 9) / (nev + 9)
    lastev = np.full(NU, -1, np.int64); np.maximum.at(lastev, eu[pe], ts[pe])
    ho, hts = Z["h_off"], Z["h_ts"]
    hl = (ho[e_idx + 1] - ho[e_idx]).astype(float)
    warm = np.array([(hts[ho[e]:ho[e + 1]] < T0).mean() if ho[e + 1] > ho[e] else -1 for e in e_idx])
    return {"log_nev": np.log1p(nev[u]), "log_evidence": np.log1p(nclk[u]), "h_len": hl, "warm_share": warm,
            "h_lastev": np.where(lastev[u] > 0, np.log1p((e_ts - lastev[u]) / 3600), -1), "delay_h": (e_ts - c) / 3600,
            "past_hc": hc[u]}

def first_after(c):
    m = np.where(ts >= c)[0]; o = m[np.lexsort((ts[m], eu[m]))]; uu = eu[o]
    return o[np.r_[True, uu[1:] != uu[:-1]]]

# 集合:val は pool の va_rowidx(行)→ イベント、d6 は magpie_d6_rows → イベント、eval は全イベント
P = np.load(f"{FD}/pool/pool_r6_rg.npz"); vri = P["va_rowidx"].astype(np.int64); y_va = P["y_va"].astype(int)
va_ev_rows = r_ev[vri]; va_e = va_ev_rows.reshape(-1, 10)[:, 0]
d6r = np.load(f"{FD}/magpie_d6_rows.npy").astype(np.int64); d6_e = r_ev[d6r].reshape(-1, 10)[:, 0]; y_d6 = tr["r_click"][d6r].astype(int)
ev_e = np.arange(len(ev["e_ts"]))
print(f"val events {len(va_e)} (first-after-C4 check: {np.isin(va_e, first_after(C4)).mean():.4f}), d6 events {len(d6_e)} "
      f"(check {np.isin(d6_e, first_after(C6)).mean():.4f}), eval {len(ev_e)}", flush=True)
FS = {"val": ufeats(C4, va_e, tr), "d6": ufeats(C6, d6_e, tr), "eval": ufeats(C7, ev_e, ev)}
names = list(FS["val"])

print("\n# (A1) 特徴ごとの平均と、eval の位置(0 = val、1 = d6、(eval − val)/(d6 − val))")
for k in names:
    a, b, c_ = (FS[s][k].mean() for s in ("val", "d6", "eval"))
    print(f"{k:13s} val {a:8.4f}  d6 {b:8.4f}  eval {c_:8.4f}  position {(c_ - a) / (b - a + 1e-12):+.3f}")
qs = [0.1, 0.25, 0.5, 0.75, 0.9]
for k in ("log_nev", "log_evidence"):
    print(f"{k} quantiles {qs}: " + " | ".join(f"{s} {np.round(np.quantile(FS[s][k], qs), 2)}" for s in ("val", "d6", "eval")))

PRM = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
def XY(A, B, cols):
    X = np.vstack([np.column_stack([FS[s][k] for k in cols]) for s in (A, B)])
    return X, np.r_[np.zeros(len(FS[A][cols[0]])), np.ones(len(FS[B][cols[0]]))]
def oof(X, y):
    o = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        o[b] = lgb.train(PRM, lgb.Dataset(X[a], y[a]), 300).predict(X[b])
    return o
SETS = {"all": names, "no_delay": [k for k in names if k != "delay_h"],
        "evidence_only": ["log_evidence"], "nev_only": ["log_nev"], "nev+evidence+hlen+warm": ["log_nev", "log_evidence", "h_len", "warm_share"]}
print("\n# (A2) 敵対的 AUC(5 分割)と、val vs d6 分類器の eval への投影(OOF 平均で 0 = val、1 = d6)")
print("features\tval_vs_d6\tval_vs_eval\td6_vs_eval\tproj_eval")
for sn, cols in SETS.items():
    r = []
    for A, B in (("val", "d6"), ("val", "eval"), ("d6", "eval")):
        X, y = XY(A, B, cols); r.append(roc_auc_score(y, oof(X, y)))
    X, y = XY("val", "d6", cols); o = oof(X, y)
    m = lgb.train(PRM, lgb.Dataset(X, y), 300); pe = m.predict(np.column_stack([FS["eval"][k] for k in cols]))
    a_, b_ = o[y == 0].mean(), o[y == 1].mean()
    print(f"{sn}\t{r[0]:.4f}\t{r[1]:.4f}\t{r[2]:.4f}\t{(pe.mean() - a_) / (b_ - a_):+.3f}", flush=True)

# ---------------- (B) 入れ替えの分解 ----------------
def row_contrib(y, s_old, s_new):
    """全体 AUC の変化を各行に配分(合計 = ΔAUC)"""
    def counts(s):
        o = np.argsort(s, kind="mergesort"); _, inv = np.unique(s[o], return_inverse=True)
        yp = np.bincount(inv, y[o]); yn = np.bincount(inv, 1 - y[o])
        neg_below = np.cumsum(yn) - yn + 0.5 * yn          # 同点は半分
        pos_above = yp.sum() - np.cumsum(yp) + 0.5 * yp
        out = np.empty(len(s)); g = inv
        out[o] = np.where(y[o] == 1, neg_below[g], pos_above[g]); return out
    Pn, Nn = y.sum(), len(y) - y.sum()
    return (counts(s_new) - counts(s_old)) / (2 * Pn * Nn)

ev_bins = np.quantile(FS["val"]["log_evidence"], np.linspace(0, 1, 11)[1:-1])
def binof(x): return np.searchsorted(ev_bins, x, side="right")
bv, bd, be = binof(FS["val"]["log_evidence"]), binof(FS["d6"]["log_evidence"]), binof(FS["eval"]["log_evidence"])
share = lambda b: np.bincount(b, minlength=10) / len(b)
print("\n# (B0) 証拠量の十分位(val の分位で区切る)のイベント割合")
print("bin\tlog_evid_upper\tval\td6\teval")
for k in range(10):
    print(f"{k}\t{(ev_bins[k] if k < 9 else np.inf):.2f}\t{share(bv)[k]:.3f}\t{share(bd)[k]:.3f}\t{share(be)[k]:.3f}")

def decomp(y, s_old, s_new, b_ev, tag):
    rc = row_contrib(y, s_old, s_new); ce = rc.reshape(-1, 10).sum(1)     # イベント単位
    tot = ce.sum(); per = np.array([ce[b_ev == k].sum() for k in range(10)])
    cnt = np.bincount(b_ev, minlength=10)
    w_eval = share(be) * len(b_ev)                                        # eval の分布で同じ総数に揃える
    w_d6 = share(bd) * len(b_ev)
    exp_eval = (per / np.maximum(cnt, 1) * w_eval).sum(); exp_d6 = (per / np.maximum(cnt, 1) * w_d6).sum()
    print(f"\n# {tag}: ΔAUC {tot:+.6f}(own distribution) | reweighted to eval {exp_eval:+.6f} | to d6 {exp_d6:+.6f}")
    print("bin\tcontrib(e-5)\tper-event(e-9)")
    for k in range(10):
        print(f"{k}\t{per[k] * 1e5:+.2f}\t{per[k] / max(cnt[k], 1) * 1e9:+.2f}")
    return per, cnt

P5 = np.load(f"{FD}/box2_PROBE_P5_va.npy").ravel().astype(float)
f24 = np.load(f"{FD}/fm_f24_va.npy").ravel().astype(float); jb = np.load(f"{FD}/magpie_f24jb015bu03_va.npy").ravel().astype(float)
assert len(P5) == len(f24) == len(jb) == len(y_va)
base_auc = roc_auc_score(y_va, P5)
G = np.round(np.arange(0.04, 0.1201, 0.005), 3)
aucs = [roc_auc_score(y_va, P5 - 0.07 * f24 + g * jb) for g in G]; g_best = float(G[int(np.argmax(aucs))])
print(f"\nP5 val AUC {base_auc:.6f}; swap best g {g_best} AUC {max(aucs):.6f} (Δ {max(aucs) - base_auc:+.6f}, in-sample g)")
decomp(y_va, P5, P5 - 0.07 * f24 + g_best * jb, bv, f"(B1) P5 swap f24 -> {g_best}·jb015bu03 on val")
decomp(y_va, P5, P5 - 0.07 * f24 + 0.07 * jb, bv, "(B1b) P5 swap with g = 0.07 (box3 FINAL median)")
# (ii) 単体どうし(順位に直してから)
rk = lambda x: np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort").astype(float)
print(f"\nstandalone AUC val: f24 {roc_auc_score(y_va, f24):.5f} jb015bu03 {roc_auc_score(y_va, jb):.5f}")
decomp(y_va, rk(f24), rk(jb), bv, "(B2) standalone jb015bu03 vs f24 on val")
f24d = np.load(f"{FD}/magpie_d6_f24.npy").ravel().astype(float); jbd = np.load(f"{FD}/magpie_d6_jb015bu03.npy").ravel().astype(float)
print(f"standalone AUC d6: f24 {roc_auc_score(y_d6, f24d):.5f} jb015bu03 {roc_auc_score(y_d6, jbd):.5f}")
decomp(y_d6, rk(f24d), rk(jbd), bd, "(B3) standalone jb015bu03 vs f24 on d6")
print("DONE")
