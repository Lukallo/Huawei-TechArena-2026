# 服部:類似度で IIA を緩める選択モデルを「列」に書き直す(2026-11-04 UTC)

依頼元:Marsellus(02:48 UTC)。背景:vincent の「スレート内代替」(ppmi16)が P5 上で +0.000044(P 0.95)。
目的:マーケティング・計量経済・交通の選択モデルと推薦のスレート最適化から、類似度で IIA を緩める**具体的な式**を集め、私たちの 10 候補 + 不クリックの設定で**候補 j ごとの値(イベント内で平均を引く)**として計算できる形にする。
実装:`tools/hattori/iia_cols.py` の `iia_columns(V, S, b)`(numpy のみ)。V = アイテムベクトル、S = (n, 10) の候補、b = (n, 10) の基礎効用(例:β⟨u, v_j⟩ + γ·再クリック)。すべての列はイベント内で平均を引いて返す。

## 記号
- 候補集合 S(|S| = 10)、候補 j の基礎効用 V_j(私たちの taste と再クリックの線形和でよい)、不クリックの効用 V_0 = c_u(ユーザー定数)。
- 類似度 s_jk:アイテムベクトルの cos ⟨v_j, v_k⟩、または PPMI の共起。s⁺_jk = max(s_jk, 0)。
- **不クリックの扱い**:以下の列はすべてイベント内で平均を引くので、イベント単位の量(不クリック確率、c_u)とは独立。PCL / CNL では「不クリック」を単独のネスト(他と相関なし)として置けば、10 候補内の相対確率の式は下のとおりになる。

## モデルと列

### 1. 文脈依存モデル CDM(Seshadri, Peysakhovich, Ugander, ICML 2019)
- 出典:https://proceedings.mlr.press/v97/seshadri19a.html (arXiv 1902.03266)
- 式:P(j | S) ∝ exp(u_j + Σ_{k∈S∖j} p_kj)。低ランク版は p_kj = ⟨t_k, c_j⟩。IIA の破れを「候補どうしの対ごとの効果の和」で表す(一般の選択系の 2 次近似)。
- 列:t = c = −α v とおくと、**cdm_meansim_j = (1/9) Σ_{k≠j} s_jk**(他候補との平均類似度)。係数が負なら代替(似た候補が多いほどクリックされにくい)、正なら補完。
- 私たちへの意味:vincent の ppmi16 はこれの PPMI 類似度版と同じ形のはず。

### 2. 線形文脈ロジット LCL(Tomlinson & Benson, KDD 2021)
- 出典:https://www.cs.cornell.edu/~arb/papers/LCL-choice-KDD-2021.pdf (arXiv 2009.03417)
- 式:U_j = (θ + A·x̄_S)ᵀ x_j、x̄_S は候補集合の特徴量の平均。特徴量の重要度が集合の平均で線形に変わる。
- 列:(a) 特徴量 = v、A = −αI → cdm_meansim と同じ。(b) 特徴量 = 基礎効用 b、A = α → **lcl_taste_x_others_j = b_j × mean_{k≠j} b_k**(良い候補が多いときに自分の taste の効きが変わるか)。

### 3. C-logit(Cascetta, Nuzzolo, Russo, Vitetta 1996)とパスサイズ・ロジット(Ben-Akiva & Bierlaire 1999)
- 出典:交通の経路選択。日本語の適用例は安藤・高山・中山(金沢大学、経路選択で C-logit が最も適合):https://kanazawa-u.repo.nii.ac.jp/record/8418/files/TE-PR-TAKAYAMA-J-435.pdf 。比較は Frejinger & Bierlaire (STRC 2006):https://www.strc.ch/2006/Frejinger_Bierlaire_STRC_2006.pdf
- 式:U_j = V_j − β_CF · CF_j。CF_j = log Σ_{k∈S} (L_jk / √(L_j L_k))^γ(経路の重なり率)。パスサイズは ln PS_j = ln Σ_a (l_a / L_j)(1 / Σ_k δ_ak) を確定項に足す。
- 列:重なり率 → s⁺_jk、s_jj = 1 として **clogit_cf_g1_j = log(1 + Σ_{k≠j} s⁺_jk)**、γ = 2 版 **clogit_cf_g2**。パスサイズは −log(1 + Σ s⁺) で γ = 1 の C-logit と同じ形。

### 4. 一般化パスサイズ GPS(Ramming 2002 の考え方を候補集合に)
- 式:PS_j = 1 / Σ_{k∈S} s_jk·(e^{V_k}/e^{V_j})^φ。似ていて、**しかもより良い**候補ほど強く j の取り分を奪う。
- 列:**gps_phi_j = −log Σ_{k∈S} s⁺_jk·exp(φ(b_k − b_j))**(s_jj = 1、φ = 1)。

### 5. 対組合せロジット PCL(Koppelman & Wen 2000)
- 式:P_j = Σ_{k≠j} P(jk)·P(j | jk)。P(j | jk) = e^{V_j/μ_jk} / (e^{V_j/μ_jk} + e^{V_k/μ_jk})、P(jk) = (e^{V_j/μ_jk} + e^{V_k/μ_jk})^{μ_jk} / Σ_{対}(…)^{μ}、μ_jk = 1 − σ_jk(σ = 0 で MNL)。
- 列:σ_jk = λ·s⁺_jk(λ = 0.5、上限 0.95)として、**pcl_logratio_j = log P_j^PCL − log P_j^MNL**(10 候補内、不クリックは単独ネスト)。融合では基礎の確率の対数に足すオフセットとして使える。

### 6. 交差ネスト・ロジット CNL / 一般化ネスト・ロジット GNL(Vovsha 1997; Wen & Koppelman 2001; Bierlaire 2006)
- 日本語:高橋啓・大野髙裕「効用最大化と矛盾する心理的効果の GEV モデルにおける表現」オペレーションズ・リサーチ学会和文論文誌 57 巻(2014)。妥協効果と魅力効果を GNL で効用最大化と整合的に表現できると示す:https://orsj.org/wp-content/or-archives50/pdf/j_mag/Vol.57_J_067.pdf
- 式:P_j = Σ_m [(α_jm e^{V_j})^{1/μ_m} / Σ_{k∈m}(α_km e^{V_k})^{1/μ_m}] · [Σ_{k∈m}(α_km e^{V_k})^{1/μ_m}]^{μ_m} / Σ_{m'}[…]^{μ_m'}。
- 列(未実装、作り方):α_jm = softmax_m(κ⟨v_j, c_m⟩)(c_m は 8 次元のアイテムベクトルの k-means 重心、m = 1…16)、μ_m = μ 共通。**cnl_logratio_j = log P_j^CNL − log P_j^MNL**。PCL と同じ働きで、ネストが固定の分だけ粗い。PCL が効けば試す価値は低い。

### 7. DPP(行列式点過程)の新規性(Kulesza & Taskar 2012; Chen, Zhang, Zhou NeurIPS 2018(Hulu); Wilhelm et al. CIKM 2018(YouTube))
- 式:L = diag(q)·K·diag(q)、P(Y) ∝ det(L_Y)。j を足したときの増分は log q_j² + log(K_jj − K_{j,−j} K_{−j,−j}⁻¹ K_{−j,j})。
- 列:K = s + εI として **dpp_novelty_j = log(1 / (K⁻¹)_jj) = log(1 − R_j²)**(他 9 候補のベクトルの張る空間から j がどれだけはみ出すか)。
- 注意:8 次元ベクトルで 10 候補だと K は低ランクに近く、R_j² が 1 に張り付きやすい(ε に敏感)。

### 8. MMR(Carbonell & Goldstein 1998)
- 列:**mmr_maxsim_j = max_{k≠j} s_jk**(最も似た他候補との類似度)。

### 9. 妥協効果・魅力(おとり)効果(Simonson 1989; Huber, Payne, Puto 1982; Kivetz, Netzer, Srinivasan 2004; 高橋・大野 2014)
- 列:**compromise_negdist_j = −‖v_j − v̄_S‖²**(重心に近い候補ほど選ばれるなら正)。
- 魅力効果の判別:類似度を「より良い候補との類似」と「より悪い候補との類似」に分ける。
  **sim_better_j = (1/9) Σ_{k≠j} s⁺_jk·1[b_k > b_j]**、**sim_worse_j = (1/9) Σ_{k≠j} s⁺_jk·1[b_k < b_j]**。
  代替(ネスト型)なら両方とも負、魅力効果(似ていて劣るおとりが j を引き立てる)なら sim_worse が正。

### 10. 混合ロジット(嗜好の不確実性):参考
- E_u[softmax(β⟨u, v⟩)] は、u の事後の広がりが、似た候補どうしの取り分の奪い合いを自然に生む(IIA が破れる最も標準的な理由)。私たちの事後予測型オフセット(f24、W6b)は既にこれを持っている。上の列はそれを**超える**分を測ることになる。

## 手元のデータでの簡易確認(参照用の弱いベクトル)
- 設定:学習データのうち C4 ≤ ts < C7 のクリックありイベント 184,804 件。アイテムベクトルは C4 より前のクリック(ウォームアップ込み)の user×item 行列を乱択 SVD(k = 16)した単位ベクトル(**弱い**:taste の係数 0.17)。基礎 = 条件付きロジット(taste、再クリック)。イベントを乱択で半分に分け、学習半分で当てて、検定半分の対数尤度の改善を見た。
- 結果(各列を基礎に 1 つ足したとき):

| 列 | 係数(標準化) | LR(学習半分) | 検定半分 ΔLL/イベント ×1e4 |
|---|---|---|---|
| sim_better | **−0.040** | 79.5 | **+4.81** |
| pcl_logratio | +0.035 | 68.9 | +3.02 |
| cdm_meansim | −0.031 | 64.8 | +2.89 |
| clogit_cf_g1 | −0.030 | 59.5 | +2.88 |
| compromise_negdist | −0.030 | 62.3 | +2.84 |
| gps_phi | +0.039 | 64.0 | +2.79 |
| clogit_cf_g2 | −0.021 | 32.1 | +1.44 |
| mmr_maxsim | −0.011 | 9.1 | +0.45 |
| sim_worse | +0.003 | 0.2 | +0.07 |
| dpp_novelty | +0.007 | 3.8 | −0.07 |
| lcl_taste_x_others | −0.005 | −0.6 | −0.07 |

- 読み取り:
  1. **代替(IIA の破れ)の向きは全部の類似度列でそろう**:他候補と似ているほどクリックされにくい(cdm / C-logit / 妥協の符号が負、PCL / GPS が正)。vincent の結果と一致。
  2. **効いているのは「似ていて、より良い」候補だけ**(sim_better −0.040、sim_worse は 0)。魅力効果(おとり)はない。**ネスト型の代替**で、PCL・GPS の考え方どおり。
  3. 妥協効果の列は符号が負(重心から遠いほど選ばれる)。これは「混み合っていない」の言い換えで、独立の効果ではない(cdm_meansim とほぼ同じ改善量)。
  4. DPP・MMR・LCL は弱いか無効。
- 注意:ベクトルが弱いので、類似度列の一部は「taste の測りそこない」の代わりをしている可能性がある。本番の判定は、私たちのベクトル(K24 / 8 次元の球面)と P5 の基礎の上で行う必要がある。

## box で試す順番(各 30 分以内、既存のゲートにそのまま入る)
1. **sim_better(より良い候補との類似の和)**:vincent の ppmi16 の「平均類似度」を、「自分より基礎効用(P5 のイベント内順位でよい)が高い候補との類似」だけに絞る。手元では平均類似度の 1.7 倍の改善。ppmi16 の上に足す形と置き換える形の両方を測る。
2. **pcl_logratio(λ を 0.25 / 0.5 / 0.75)**:P5 の確率を V_j に使えば、そのまま log 確率のオフセットになる。
3. **gps_phi(φ を 0.5 / 1 / 2)**:sim_better の滑らかな版。1 と 2 のどちらか一方が通れば十分。
- 使い方:`from tools.hattori.iia_cols import iia_columns`(または関数をコピー)、`cols = iia_columns(V, S, b)`。V は C4(検証側)と C7(評価側)でそれぞれ当てたもの、b は同じ区切りの P5 の logit(または taste)。

## 出典一覧
- Seshadri, Peysakhovich, Ugander (2019) ICML, PMLR 97:5660–5669 — https://proceedings.mlr.press/v97/seshadri19a.html
- Tomlinson & Benson (2021) KDD — https://www.cs.cornell.edu/~arb/papers/LCL-choice-KDD-2021.pdf
- Cascetta et al. (1996) C-logit; Ben-Akiva & Bierlaire (1999) パスサイズ; Frejinger & Bierlaire (2006) STRC — https://www.strc.ch/2006/Frejinger_Bierlaire_STRC_2006.pdf
- 安藤・高山・中山(金沢大学)経路選択での C-logit の適合 — https://kanazawa-u.repo.nii.ac.jp/record/8418/files/TE-PR-TAKAYAMA-J-435.pdf
- Koppelman & Wen (2000) PCL, Transportation Research B; Wen & Koppelman (2001) GNL; Vovsha (1997) CNL; Bierlaire (2006) CNL の理論(式は私の既知知識。本文は未読)
- 高橋啓・大野髙裕 (2014) オペレーションズ・リサーチ学会和文論文誌 57 — https://orsj.org/wp-content/or-archives50/pdf/j_mag/Vol.57_J_067.pdf (抄録のみ確認)
- Kulesza & Taskar (2012) DPP; Chen, Zhang, Zhou (2018) NeurIPS 高速貪欲 MAP; Wilhelm et al. (2018) CIKM YouTube の DPP(式は既知知識)
- Carbonell & Goldstein (1998) MMR; Simonson (1989)、Huber, Payne, Puto (1982)、Kivetz, Netzer, Srinivasan (2004) 文脈効果(既知知識)
- Ramming (2002) 一般化パスサイズ(MIT 博士論文、既知知識)
