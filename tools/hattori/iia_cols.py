# 服部:類似度で IIA を緩める選択モデル(CDM / LCL / C-logit / 一般化パスサイズ / PCL / DPP / MMR / 妥協・魅力効果)を
# 「候補 j ごとの列(イベント内で平均を引く)」として計算し、簡易な条件付きロジットの基礎モデルに足したときの
# 尤度の改善(学習半分で当てて、検定半分で評価)を出す。numpy だけで動く(scipy / torch 不要)。
#
# 使い方:python -I tools/hattori/iia_cols.py <data_dir> [item_vec.npy]
#   item_vec.npy を与えるとそれを使う((50000, d)、私たちの K24 / 球面 8 次元の推定値など。C4 で当てたものを推奨)。
#   与えないときは、C4 より前のクリック(ウォームアップ履歴 + 学習期間のクリック)の user×item 行列を乱択 SVD(k=16)して
#   単位ベクトルにしたものを使う(参照用の弱いベクトル。符号と相対順位を見る目的)。
# 対象:学習データのうち C4 ≤ ts < C7 の、クリックありイベント(10 択の条件付きロジット。不クリックはイベント定数なので
#   イベント内で平均を引いた列には影響しない)。
# 本番で使うときは、box の列関数 `iia_columns(V, S, b)`(下)を、私たちの V(アイテムベクトル)と b(基礎効用、例:taste)で呼ぶ。
import sys, numpy as np

T0, DAY = 1737331200, 86400
C4, C7 = T0 + 4 * DAY, T0 + 7 * DAY
rng = np.random.default_rng(0)


# ----------------------------------------------------------------------------------------------
# 列の定義(1 イベント = 10 候補、ここでは全イベントをまとめてベクトル化)
#   V   : (n_items, d) アイテムベクトル(単位ベクトル推奨)
#   S   : (n_ev, 10) 候補アイテム
#   b   : (n_ev, 10) 基礎効用(例:β<u, v_j> + γ·再クリック)。「より良い/より悪い」の区別と PCL / GPS の重みに使う
# 返り値:dict 名前 -> (n_ev, 10)、すべてイベント内で平均を引いた後の値
# ----------------------------------------------------------------------------------------------
def iia_columns(V, S, b, lam_pcl=0.5, phi=1.0, eps_dpp=1e-3):
    X = V[S]                                    # (n, 10, d)
    s = np.einsum("nid,njd->nij", X, X)         # 類似度 s_jk(単位ベクトルなら cos)
    n, K = S.shape
    eye = np.eye(K, dtype=bool)
    off = ~eye
    sp = np.clip(s, 0, None)                    # 非負に切った類似度(重なり率の代わり)
    out = {}
    # (1) CDM / LCL(特徴量 = v、A = -αI):他候補との平均類似度。正の係数なら補完、負なら代替(IIA の破れ)
    out["cdm_meansim"] = (s * off).sum(2) / (K - 1)
    # (2) 「似ていて、より良い」と「似ていて、より悪い」に分ける(代替 vs 魅力効果/おとり効果の判別)
    better = b[:, None, :] > b[:, :, None]      # better[n, j, k] = b_k > b_j
    out["sim_better"] = (sp * off * better).sum(2) / (K - 1)
    out["sim_worse"] = (sp * off * ~better).sum(2) / (K - 1)
    # (3) C-logit のコモナリティ・ファクター(Cascetta 1996):CF_j = log Σ_{k∈S} s_jk^γ(s_jj = 1)
    out["clogit_cf_g1"] = np.log1p((sp * off).sum(2))
    out["clogit_cf_g2"] = np.log1p((sp ** 2 * off).sum(2))
    # (4) 一般化パスサイズ(Ramming 2002 の GPS を候補集合に読み替え):ln GPS_j = -log Σ_k s_jk · exp(φ(b_k - b_j))
    w = np.where(eye, 1.0, sp) * np.exp(np.clip(phi * (b[:, None, :] - b[:, :, None]), -30, 30))
    out["gps_phi"] = -np.log(w.sum(2))
    # (5) 対組合せロジット PCL(Koppelman & Wen 2000、σ_jk = λ·s_jk):log P_j^PCL - log P_j^MNL(10 候補内)
    sig = np.clip(lam_pcl * sp, 0, 0.95)
    mu = 1 - sig                                # 対ごとの尺度(1 なら MNL)
    ej = np.exp((b - b.max(1, keepdims=True)))  # 数値安定化
    with np.errstate(divide="ignore"):
        lj = np.log(ej)
    a = np.exp(lj[:, :, None] / mu)             # e^{V_j/μ_jk}
    bb = np.exp(lj[:, None, :] / mu)            # e^{V_k/μ_jk}
    pair = (a + bb)
    num = (a * pair ** (mu - 1)) * off          # P(j|jk)·(対の包括値)^μ の分子部分
    den = (pair ** mu * off).sum((1, 2)) / 2    # Σ_{対} (e^{V_j/μ}+e^{V_k/μ})^μ
    p_pcl = num.sum(2) / den[:, None]
    p_mnl = ej / ej.sum(1, keepdims=True)
    out["pcl_logratio"] = np.log(p_pcl) - np.log(p_mnl)
    # (6) DPP の新規性(Kulesza & Taskar 2012; Chen et al. 2018; Wilhelm et al. 2018):
    #     log(K_jj - K_{j,-j} K_{-j,-j}^{-1} K_{-j,j}) = log(1 - R_j^2)、K = s + εI(PSD)
    Kmat = s + eps_dpp * np.eye(K)[None]
    Kinv = np.linalg.inv(Kmat)
    out["dpp_novelty"] = -np.log(np.einsum("njj->nj", Kinv))   # 1 / (K^{-1})_jj = Schur 補行列
    # (7) MMR(Carbonell & Goldstein 1998):最も似た他候補との類似度
    out["mmr_maxsim"] = np.where(off, s, -np.inf).max(2)
    # (8) 妥協効果(高橋・大野 2014 GNL; Kivetz et al. 2004):スレート重心からの距離(中央にある候補ほど選ばれる)
    cen = X.mean(1, keepdims=True)
    out["compromise_negdist"] = -((X - cen) ** 2).sum(2)
    # (9) LCL を嗜好の向きで(A = α u u^T 相当):自分の基礎効用 × 他候補の平均基礎効用
    out["lcl_taste_x_others"] = b * ((b.sum(1, keepdims=True) - b) / (K - 1))
    return {k: v - v.mean(1, keepdims=True) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------
# 参照用:データから弱いアイテムベクトルを作る(乱択 SVD、numpy のみ)
# ----------------------------------------------------------------------------------------------
def ref_vectors(tr, k=16, it=3):
    ho, hi, hts = tr["h_off"], tr["h_item"], tr["h_ts"]
    ev_user = tr["e_user"]
    # 各イベントの履歴(≤20 クリック、ウォームアップ込み)のうち C4 より前のもの -> (user, item) の重複なし集合
    n_ev = len(ev_user)
    ev_of_h = np.repeat(np.arange(n_ev), np.diff(ho))
    m = hts < C4
    key = np.unique(ev_user[ev_of_h[m]].astype(np.int64) * 50000 + hi[m])
    uu, ii = (key // 50000).astype(np.int64), (key % 50000).astype(np.int64)
    NU = int(ev_user.max()) + 1
    # tf-idf 風の重み:人気アイテムを弱める
    df = np.bincount(ii, minlength=50000).astype(float)
    w = 1.0 / np.sqrt(np.maximum(df[ii], 1))
    def X_mul(Q):   # (50000, k) -> (NU, k)
        Y = np.zeros((NU, Q.shape[1]))
        for c in range(Q.shape[1]):
            Y[:, c] = np.bincount(uu, w * Q[ii, c], minlength=NU)
        return Y
    def Xt_mul(Y):  # (NU, k) -> (50000, k)
        Q = np.zeros((50000, Y.shape[1]))
        for c in range(Y.shape[1]):
            Q[:, c] = np.bincount(ii, w * Y[uu, c], minlength=50000)
        return Q
    Q = rng.standard_normal((50000, k + 8))
    for _ in range(it):
        Q, _ = np.linalg.qr(Xt_mul(X_mul(Q)))
    Y = X_mul(Q)                                # B^T = (X Q)^T
    Ub, sv, Wt = np.linalg.svd(Y, full_matrices=False)
    Vit = Q @ Wt.T[:, :k] * np.sqrt(sv[:k])     # アイテム側
    Vit /= np.maximum(np.linalg.norm(Vit, axis=1, keepdims=True), 1e-12)
    return Vit


# ----------------------------------------------------------------------------------------------
# 条件付きロジット(10 択、クリックありイベント)をニュートン法で当てる
# ----------------------------------------------------------------------------------------------
def fit_clogit(F, y, iters=25, l2=1e-4):
    n, K, p = F.shape
    w = np.zeros(p)
    for _ in range(iters):
        z = F @ w; z -= z.max(1, keepdims=True); P = np.exp(z); P /= P.sum(1, keepdims=True)
        Fy = F[np.arange(n), y]; Fm = np.einsum("nk,nkp->np", P, F)
        g = (Fy - Fm).sum(0) - l2 * w * n
        D = F - Fm[:, None, :]
        H = -np.einsum("nk,nkp,nkq->pq", P, D, D) - l2 * n * np.eye(p)
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-8: break
    return w

def loglik(F, y, w):
    z = F @ w; z -= z.max(1, keepdims=True)
    return (z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).sum()


def main():
    D = sys.argv[1]
    tr = np.load(f"{D}/train.npz")
    V = np.load(sys.argv[2]).astype(float) if len(sys.argv) > 2 else ref_vectors(tr)
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    ev0 = tr["r_ev"].reshape(-1, 10)[:, 0]
    S = tr["r_item"].reshape(-1, 10).astype(np.int64)
    C = tr["r_click"].reshape(-1, 10)
    ts = tr["e_ts"][ev0]
    sel = np.where((ts >= C4) & (ts < C7) & (C.sum(1) > 0))[0]
    print(f"clicked events in [C4, C7): {len(sel)}; item vectors {V.shape}")
    # 基礎効用の材料:イベント自身の履歴(≤20、ウォームアップ込み、すべてイベント時刻より前)
    ho, hi = tr["h_off"], tr["h_item"]
    e = ev0[sel]
    lens = ho[e + 1] - ho[e]
    rows = np.repeat(np.arange(len(e)), lens)
    pos = np.repeat(ho[e] - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
    hitem = hi[pos]
    u = np.zeros((len(e), V.shape[1]))
    np.add.at(u, rows, V[hitem])
    u /= np.maximum(lens[:, None], 1)
    Ss = S[sel]
    taste = np.einsum("nd,nkd->nk", u, V[Ss])
    hk = np.unique(rows.astype(np.int64) * 50000 + hitem)
    rep = np.isin(np.arange(len(e))[:, None].astype(np.int64) * 50000 + Ss, hk).astype(float)
    y = C[sel].argmax(1)
    # 半分割(イベントの乱択)
    half = rng.random(len(e)) < 0.5
    def z(x): x = x - x.mean(1, keepdims=True); return x / x.std()
    base = np.stack([z(taste), rep - rep.mean(1, keepdims=True)], 2)
    wb = fit_clogit(base[half], y[half])
    llb = loglik(base[~half], y[~half], wb)
    print(f"base (taste, rep): w {np.round(wb, 3)}; held-out loglik/event {llb / (~half).sum():.5f}")
    b = base @ wb                                # 基礎効用(学習半分の係数で)
    cols = iia_columns(V, Ss, b, phi=1.0)
    print("column\tw_col\tLR(train half)\theld-out dLL/event (x1e4)\theld-out dLL total")
    for name, col in cols.items():
        F = np.concatenate([base, (col / max(col.std(), 1e-12))[:, :, None]], 2)
        w = fit_clogit(F[half], y[half])
        lr = 2 * (loglik(F[half], y[half], w) - loglik(base[half], y[half], wb))
        d = loglik(F[~half], y[~half], w) - llb
        print(f"{name}\t{w[-1]:+.4f}\t{lr:.1f}\t{1e4 * d / (~half).sum():+.2f}\t{d:+.1f}")
    print("DONE")


if __name__ == "__main__":
    main()
