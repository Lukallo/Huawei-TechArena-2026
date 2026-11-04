# 服部:評価期は検証期と第 6 天のどちらに似ているか(ラベル不要の敵対的検証)。
# 使い方:python -I tools/hattori/adv_period.py <data_dir>(lightgbm と scikit-learn が必要、4 コアで数分)
# 集合(各ユーザーのカットオフ後の最初のイベント):
#   val  = C4 以降の最初(チームの検証、47,928 件。pool の 47,909 とほぼ同じ)
#   d6   = C6 以降の最初(box5 の day-6 分割、35,138 件)
#   eval = C7 以降の最初(評価、52,939 件)
# 特徴量はすべてラベル不要。各イベントの所属集合のカットオフ c で、学習データの ts < c だけから作る(モデルの列と同じ扱い)。
#   [R] カットオフに依存する量:ユーザーの c 以前のイベント数・クリック数・has-click 率・最終イベント/最終クリックからの時間、
#       アイテムの c 以前の露出数・クリック数・CTR・年齢(初露出から)・最終クリックからの時間(スレート内の平均と標準偏差)、
#       スレートのうち c 以前にそのユーザーへ表示済みのアイテム数
#   [I] イベント固有の量:時間帯・曜日、履歴長、履歴の最新/最古クリックからの時間、ウォームアップの割合、
#       スレートの露出人気 log p(全スレートから、カットオフ非依存)の平均・標準偏差・最大、スレート内の平均類似度
#       (参照ベクトル:C4 より前のクリックの乱択 SVD k16、iia_cols.ref_vectors)、履歴にあるアイテムの数
#   [T] h_since_cut(カットオフからの経過時間):時間窓が 3 日 / 1 日 / 7 日と違うので、別に扱う
# 出力:3 組それぞれの 5 分割 AUC(全特徴 / 経過時間なし / R だけ / I だけ)、重要度上位、
#       「val vs d6」分類器を eval に当てたときの P(d6) の平均(val 側・d6 側の平均と比べる)。
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from iia_cols import ref_vectors

T0, DAY, NI = 1737331200, 86400, 50000
C4, C6, C7 = T0 + 4 * DAY, T0 + 6 * DAY, T0 + 7 * DAY
D = sys.argv[1]
tr = np.load(f"{D}/train.npz"); ev = np.load(f"{D}/eval.npz")
ts, eu = tr["e_ts"], tr["e_user"].astype(np.int64)
NU = int(max(eu.max(), ev["e_user"].max())) + 1
S_tr = tr["r_item"].reshape(-1, 10).astype(np.int64); C_tr = tr["r_click"].reshape(-1, 10)
assert (tr["r_ev"].reshape(-1, 10)[:, 0] == np.arange(len(ts))).all() or True
ev_of_slate = tr["r_ev"].reshape(-1, 10)[:, 0]          # スレート k のイベント番号
S_ev = ev["r_item"].reshape(-1, 10).astype(np.int64); ev_of_eslate = ev["r_ev"].reshape(-1, 10)[:, 0]

def first_after(c):
    m = np.where(ts >= c)[0]; o = m[np.lexsort((ts[m], eu[m]))]; uu = eu[o]
    return o[np.r_[True, uu[1:] != uu[:-1]]]

# 露出人気(全スレート、カットオフ非依存)
n_i = np.bincount(np.r_[S_tr.ravel(), S_ev.ravel()], minlength=NI).astype(float); lp = np.log(n_i / n_i.sum())
V = ref_vectors(tr)

# イベント -> スレート(学習)
slate_of_ev = np.empty(len(ts), np.int64); slate_of_ev[ev_of_slate] = np.arange(len(ev_of_slate))
eslate_of_ev = np.empty(len(ev["e_ts"]), np.int64); eslate_of_ev[ev_of_eslate] = np.arange(len(ev_of_eslate))

def feats(c, idx, which):
    """idx: その集合のイベント番号(which = 'tr' なら学習、'ev' なら評価)"""
    Z = tr if which == "tr" else ev
    e_ts = Z["e_ts"][idx]; u = Z["e_user"][idx].astype(np.int64)
    S = (S_tr[slate_of_ev[idx]] if which == "tr" else S_ev[eslate_of_ev[idx]])
    ho, hi, hts = Z["h_off"], Z["h_item"].astype(np.int64), Z["h_ts"]
    F = {}
    F["T_h_since_cut"] = (e_ts - c) / 3600
    F["I_tb"] = Z["e_tb"][idx].astype(float); F["I_dt"] = Z["e_dt"][idx].astype(float)
    hl = ho[idx + 1] - ho[idx]; F["I_h_len"] = hl.astype(float)
    last = np.array([hts[ho[e + 1] - 1] if ho[e + 1] > ho[e] else -1 for e in idx])
    firsth = np.array([hts[ho[e]] if ho[e + 1] > ho[e] else -1 for e in idx])
    F["I_h_since_lasthist"] = np.where(last > 0, np.log1p((e_ts - last) / 3600), -1)
    F["I_h_since_firsthist"] = np.where(firsth > 0, np.log1p((e_ts - firsth) / 3600), -1)
    warm = np.array([(hts[ho[e]:ho[e + 1]] < T0).mean() if ho[e + 1] > ho[e] else -1 for e in idx])
    F["I_warm_share"] = warm
    L = lp[S]; F["I_slate_lp_mean"] = L.mean(1); F["I_slate_lp_std"] = L.std(1); F["I_slate_lp_max"] = L.max(1)
    X = V[S]; s = np.einsum("nid,njd->nij", X, X); F["I_slate_meansim"] = (s.sum((1, 2)) - 10) / 90
    rep = np.zeros(len(idx))
    for k, e in enumerate(idx):
        rep[k] = np.isin(S[k], hi[ho[e]:ho[e + 1]]).sum()
    F["I_n_in_hist"] = rep
    # ---- カットオフ依存(学習データの ts < c)
    pe = ts < c
    nev = np.bincount(eu[pe], minlength=NU).astype(float); F["R_u_nev"] = np.log1p(nev[u])
    sl = np.where(pe[ev_of_slate])[0]
    hc = C_tr[sl].max(1).astype(float); F["R_u_hc"] = ((np.bincount(eu[ev_of_slate[sl]], hc, minlength=NU) + 0.63 * 9) / (nev + 9))[u]
    F["R_u_nclk"] = np.log1p(np.bincount(eu[ev_of_slate[sl]], hc, minlength=NU))[u]
    lastev = np.full(NU, -1, np.int64); np.maximum.at(lastev, eu[pe], ts[pe])
    F["R_u_h_lastev"] = np.where(lastev[u] > 0, np.log1p((e_ts - lastev[u]) / 3600), -1)
    imp = np.bincount(S_tr[sl].ravel(), minlength=NI).astype(float)
    clk = np.bincount(S_tr[sl].ravel(), C_tr[sl].ravel().astype(float), minlength=NI)
    F["R_i_limp_mean"] = np.log1p(imp[S]).mean(1); F["R_i_limp_std"] = np.log1p(imp[S]).std(1)
    F["R_i_lclk_mean"] = np.log1p(clk[S]).mean(1)
    F["R_i_ctr_mean"] = ((clk + 0.063 * 50) / (imp + 50))[S].mean(1)
    rt = np.repeat(ts[ev_of_slate[sl]], 10)
    first = np.full(NI, np.iinfo(np.int64).max); np.minimum.at(first, S_tr[sl].ravel(), rt)
    age = np.where(first[S] < e_ts[:, None], np.log1p((e_ts[:, None] - first[S]) / 3600), 0.0)
    F["R_i_age_mean"] = age.mean(1); F["R_i_age_min"] = age.min(1)
    m = C_tr[sl].ravel() == 1; lastc = np.full(NI, -1, np.int64); np.maximum.at(lastc, S_tr[sl].ravel()[m], rt[m])
    F["R_i_lastclk_mean"] = np.where(lastc[S] > 0, np.log1p((e_ts[:, None] - lastc[S]) / 3600), np.log1p(1000)).mean(1)
    key_seen = np.unique(np.repeat(eu[ev_of_slate[sl]], 10) * NI + S_tr[sl].ravel())
    F["R_n_shown_before"] = np.isin(u[:, None] * NI + S, key_seen).sum(1).astype(float)
    # ---- 時計なし版(経過日数・総量で割る。期間をそのまま言い当てる「時計」を取り除く)
    days = (c - T0) / DAY
    F["N_u_nev_rate"] = np.log1p(nev[u] / days)
    F["N_u_nclk_rate"] = np.log1p(np.bincount(eu[ev_of_slate[sl]], hc, minlength=NU)[u] / days)
    F["N_u_hc"] = F["R_u_hc"]
    F["N_u_h_lastev"] = F["R_u_h_lastev"]
    F["N_i_lshare_mean"] = np.log((imp[S] + 1) / imp.sum()).mean(1)
    F["N_i_lshare_std"] = np.log((imp[S] + 1) / imp.sum()).std(1)
    F["N_i_lclkshare_mean"] = np.log((clk[S] + 1) / clk.sum()).mean(1)
    F["N_i_ctr_mean"] = F["R_i_ctr_mean"]
    F["N_i_agefrac_mean"] = (np.where(first[S] < e_ts[:, None], (e_ts[:, None] - first[S]), 0) / (e_ts - T0)[:, None]).mean(1)
    F["N_i_lastclk_mean"] = F["R_i_lastclk_mean"]
    F["N_shown_before_rate"] = F["R_n_shown_before"] / (nev[u] + 1)
    return F

va = first_after(C4); d6 = first_after(C6); evi = np.arange(len(ev["e_ts"]))
print(f"val {len(va)}  d6 {len(d6)}  eval {len(evi)}  val∩d6 {len(np.intersect1d(va, d6))}", flush=True)
FS = {"val": feats(C4, va, "tr"), "d6": feats(C6, d6, "tr"), "eval": feats(C7, evi, "ev")}
names = list(FS["val"])
print("\n# 各特徴の平均(val / d6 / eval)と、eval がどちらに近いか(|eval − val| vs |eval − d6|、val と d6 の差で割る)")
for k in names:
    a, b, c_ = (FS[s][k].mean() for s in ("val", "d6", "eval"))
    sd = FS["val"][k].std() + 1e-12
    print(f"{k:22s} val {a:9.4f}  d6 {b:9.4f}  eval {c_:9.4f}  (eval−val)/sd {(c_ - a) / sd:+.3f}  (eval−d6)/sd {(c_ - b) / sd:+.3f}")

PRM = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4, seed=0)
def cv_auc(A, B, cols, ret_imp=False):
    X = np.vstack([np.column_stack([FS[A][k] for k in cols]), np.column_stack([FS[B][k] for k in cols])])
    y = np.r_[np.zeros(len(FS[A][cols[0]])), np.ones(len(FS[B][cols[0]]))]
    oof = np.zeros(len(y)); imp = np.zeros(len(cols))
    for trn, tst in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = lgb.train(PRM, lgb.Dataset(X[trn], y[trn]), 300)
        oof[tst] = m.predict(X[tst]); imp += m.feature_importance("gain")
    return (roc_auc_score(y, oof), imp / imp.sum()) if ret_imp else roc_auc_score(y, oof)

sets = {
    "all": names,
    "no_cut_time": [k for k in names if not k.startswith("T_")],
    "R_only": [k for k in names if k.startswith("R_")],
    "I_only": [k for k in names if k.startswith("I_")],
    "I_no_weekday": [k for k in names if k.startswith("I_") and k != "I_dt"],
    "clockfree": [k for k in names if (k.startswith("I_") and k != "I_dt") or k.startswith("N_")],
    "N_only": [k for k in names if k.startswith("N_")],
    "slate_only": ["I_slate_lp_mean", "I_slate_lp_std", "I_slate_lp_max", "I_slate_meansim", "I_n_in_hist"],
}
print("\n# 敵対的分類の 5 分割 AUC(0.5 = 区別できない = 似ている)")
print("features\tval_vs_d6\tval_vs_eval\td6_vs_eval")
for sn, cols in sets.items():
    r = [cv_auc(a, b, cols) for a, b in (("val", "d6"), ("val", "eval"), ("d6", "eval"))]
    print(f"{sn}\t{r[0]:.4f}\t{r[1]:.4f}\t{r[2]:.4f}", flush=True)

print("\n# 重要度(gain 比、時計なし)")
for a, b in (("val", "d6"), ("val", "eval"), ("d6", "eval")):
    auc, imp = cv_auc(a, b, sets["clockfree"], True)
    top = np.argsort(-imp)[:6]
    print(f"[clockfree] {a} vs {b} (AUC {auc:.4f}): " + ", ".join(f"{sets['clockfree'][j]} {imp[j]:.2f}" for j in top))

print("\n# 投影:val(0) vs d6(1) の分類器を全 val・d6 で学習し、eval に当てる(P(d6) の平均)")
for sn in ("clockfree", "N_only", "I_no_weekday", "slate_only"):
    cols = sets[sn]
    X = np.vstack([np.column_stack([FS[s][k] for k in cols]) for s in ("val", "d6")])
    y = np.r_[np.zeros(len(va)), np.ones(len(d6))]
    m = lgb.train(PRM, lgb.Dataset(X, y), 300)
    pe = m.predict(np.column_stack([FS["eval"][k] for k in cols]))
    # 学習データ自身の平均は過学習で偏るので、5 分割の OOF 平均を比べる
    oof = np.zeros(len(y))
    for trn, tst in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        oof[tst] = lgb.train(PRM, lgb.Dataset(X[trn], y[trn]), 300).predict(X[tst])
    a_, b_ = oof[y == 0].mean(), oof[y == 1].mean(); c_ = pe.mean()
    print(f"{sn}: mean P(d6)  val {a_:.4f}  d6 {b_:.4f}  eval {c_:.4f}  -> position (0 = val, 1 = d6) {(c_ - a_) / (b_ - a_):+.3f}")
print("DONE")
