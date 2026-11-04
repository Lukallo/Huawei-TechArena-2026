# 服部:cdm_meansim(スレート内の他 9 候補との平均類似度)の効きが、期間でずれるユーザーの状態
# (ウォームアップの割合、事前のイベント率、履歴長、カットオフからの経過時間)で変わるか。
# C4 ≤ ts < C7 のクリックありイベントで、条件付きロジット(taste、再クリック、cdm、cdm × 状態)を学習半分で当てて検定半分で評価。
# 使い方:python -I tools/hattori/cdm_by_state.py <data_dir>
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iia_cols import ref_vectors, iia_columns, fit_clogit, loglik, C4, C7, T0
rng = np.random.default_rng(0)
D = sys.argv[1]; tr = np.load(f"{D}/train.npz")
V = ref_vectors(tr)
ev0 = tr["r_ev"].reshape(-1, 10)[:, 0]; S = tr["r_item"].reshape(-1, 10).astype(np.int64); C = tr["r_click"].reshape(-1, 10)
ts = tr["e_ts"][ev0]; eu = tr["e_user"].astype(np.int64)
sel = np.where((ts >= C4) & (ts < C7) & (C.sum(1) > 0))[0]
ho, hi, hts = tr["h_off"], tr["h_item"], tr["h_ts"]; e = ev0[sel]
lens = ho[e + 1] - ho[e]; rows = np.repeat(np.arange(len(e)), lens)
pos = np.repeat(ho[e] - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
u = np.zeros((len(e), V.shape[1])); np.add.at(u, rows, V[hi[pos]]); u /= np.maximum(lens[:, None], 1)
Ss = S[sel]; taste = np.einsum("nd,nkd->nk", u, V[Ss])
hk = np.unique(rows.astype(np.int64) * 50000 + hi[pos]); rep = np.isin(np.arange(len(e))[:, None].astype(np.int64) * 50000 + Ss, hk).astype(float)
y = C[sel].argmax(1)
warm = np.bincount(rows, (hts[pos] < T0).astype(float), minlength=len(e)) / np.maximum(lens, 1)
pre = tr["e_ts"] < C4; nev = np.bincount(eu[pre], minlength=eu.max() + 1)[tr["e_user"][e]]
state = {"warm_share": warm, "log_nev_preC4": np.log1p(nev), "h_len": lens.astype(float), "h_since_C4": (tr["e_ts"][e] - C4) / 3600.0}
def z(x): x = x - x.mean(1, keepdims=True); return x / x.std()
base = np.stack([z(taste), rep - rep.mean(1, keepdims=True)], 2)
half = rng.random(len(e)) < 0.5
wb = fit_clogit(base[half], y[half]); b = base @ wb
cdm = z(iia_columns(V, Ss, b)["cdm_meansim"])
F1 = np.concatenate([base, cdm[:, :, None]], 2); w1 = fit_clogit(F1[half], y[half])
print(f"events {len(e)}; cdm coef {w1[-1]:+.4f}")
for k, s in state.items():
    sz = (s - s.mean()) / s.std()
    F2 = np.concatenate([F1, (cdm * sz[:, None])[:, :, None]], 2); w2 = fit_clogit(F2[half], y[half])
    d = loglik(F2[~half], y[~half], w2) - loglik(F1[~half], y[~half], w1)
    # 全データで当てた交互作用の係数とその標準誤差(ブートストラップ 50 回)
    wf = fit_clogit(F2, y); bs = []
    for _ in range(50):
        ix = rng.integers(0, len(e), len(e)); bs.append(fit_clogit(F2[ix], y[ix], iters=8)[-1])
    q = np.quantile(s, [0.25, 0.75])
    print(f"{k:14s} cdm×state coef {wf[-1]:+.4f} (boot sd {np.std(bs):.4f}); cdm coef at state q25/q75: "
          f"{wf[-2] + wf[-1] * (q[0] - s.mean()) / s.std():+.4f} / {wf[-2] + wf[-1] * (q[1] - s.mean()) / s.std():+.4f}; held-out dLL {d:+.1f}")
