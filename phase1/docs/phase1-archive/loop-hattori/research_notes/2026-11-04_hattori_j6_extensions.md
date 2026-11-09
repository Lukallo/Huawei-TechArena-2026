# 服部:J6(条件付きロジットのユーザー事後)をモデル由来で強くする拡張 2 つ(2026-11-04 UTC)

依頼元:Marsellus(08:57 UTC)。対象:jules の J6 clbu045n8(`loop-jules:docs/LOOP_jules/jules_cl.py`、B 12、BUA 0.45、K 96、KS 0.7、IS 8 seed)。val +0.0000217(P 0.92)、d6 +0.0000465 で、両期間で唯一合格した。
実装:`tools/hattori/jules_clx.py`(jules_cl.py のコピー + 2 つのスイッチ)。**両方 0 なら J6 と同じ乱数・同じ出力**(偽ベクトルで回帰確認、最大差 0.0)。

## J6 の現状(コードから)
- 尤度:**クリックありのイベントだけ**、各クリックを 10 候補の softmax(外部選択肢なし)、ウォームアップのクリックは LW·β_u u·v。
- β_u = B·exp(BUA·z(log1p 証拠量)):**推定していない**(証拠量の決定的な関数)。
- 事後:joint-MAP の u を中心とする vMF 提案(κ は条件付きロジットのラプラス近似 × KS)、K 個の重点サンプリング(IS)。
- 列:イベント内の予測取り分 s_i = Σ_k w_k softmax(β_u u_k·v)_i の log を、イベント内で平均を引いて標準化。

## 拡張 1:不クリックのイベントも 11 択の尤度で使う(`W_NC`)
- 根拠:マーケティングの選択モデル(選択型コンジョイント)では「どれも選ばない」(非購買)選択肢を入れて推定するのが標準で、入れないと選好が歪む(例:MetricGate の CBC 解説 https://metricgate.com/docs/ja/choice-based-conjoint-mnl/ )。私たちの生成も 11 択(不クリック = ユーザー固有の定数)。J6 は約 37 % の不クリックのイベント(学習 C4 以前で 145,612 件)を捨てている。
- 式:z_k = β_u u·v_k、c_u = 不クリックの効用。
  P(j | 11 択) = e^{z_j} / (e^{c_u} + Σ_k e^{z_k}) より、log P(j | 11 択) = [z_j − lse(z)] + log σ(lse(z) − c_u)。
  → J6 の尤度に、**クリックありのイベントには w·log σ(lse(z) − c_u)、クリックなしのイベントには w·log σ(c_u − lse(z))** を足すだけ。
  直観:クリックしなかったスレートは「u から見て魅力がなかった」証拠で、u をそのスレートの方向から押し離す(負のフィードバック)。クリックしたスレートでは、スレート全体の魅力(lse)が高い u を好む。
- c_u(プラグイン):r_u = (n_none_u + 9·0.37) / (n_ev_u + 9)(ベータ縮小した不クリック率)、c_u = logit(r_u) + (ユーザーの全イベントでの lse(β̄_u μ_u·v) の平均、提案分布の中心で)。中心で予測の不クリック率が r_u になるように置く。
- w(尤度の重み):1 = 完全な 11 択、0 = J6。モデルの誤指定に備えて **w ∈ {0.5, 1}** を両方。
- 出力:イベント内の予測取り分は 10 候補の softmax のままなので c_u は消え、変わるのは u の事後だけ。列の形は J6 と同じ(イベント内で平均を引く)なので、そのまま同じゲートにかけられる。
- 計算量:不クリックのイベントの分だけ尤度計算が増える(約 1.3 倍)。

## 拡張 2:β_u を階層事前分布で推定して縮小する(`TAU`)
- 根拠:階層ベイズ多項ロジット(Rossi, McCulloch, Allenby 1996;Allenby & Rossi 1999、bayesm)。消費者ごとの反応係数に共通の事前分布を置き、個人の推定値を全体分布に引き寄せる。日本語:東北大学の講義資料「階層ベイズ多項ロジット」 https://www2.econ.tohoku.ac.jp/~isgk/lec_material/mr_grad2024/mr2024_13.pdf 、阿部誠「確率的ブランド選択モデルにおける異質性」(ORSJ 48 巻)https://orsj.org/wp-content/or-archives50/pdf/bul/Vol.48_02_121.pdf (いずれも検索結果の要約のみ確認)。
- 式:log β_u ~ N(log β̄_u, τ²)、β̄_u = B·exp(BUA·z_u)(= J6 の β_u を**事前の中心**にする)。IS の各サンプルで (u_k, β_k) を同時に引く:u_k は J6 と同じ vMF 提案、β_k は事前分布から引く(提案 = 事前なので β の重みは打ち消し合い、重み = 尤度 × u の事前 / u の提案)。
  予測取り分 = Σ_k w_k softmax(β_k u_k·v)。
- 意味:J6 では β_u が証拠量だけで決まる。拡張 2 では、**過去のクリックが u の方向に一貫しているユーザーほど β_u が上がり、ばらつくユーザーほど下がる**(個人の「嗜好の鋭さ」をデータから)。τ が縮小の強さ。
- τ の選び方(ラベル不要):出力の `lml_rel`(= ユーザー平均の log mean_k exp(ll − lq) = 相対的な周辺対数尤度)が最大の τ。同じ SEED・同じ W_NC の中でだけ比較できる。候補 τ ∈ {0.25, 0.4, 0.6}(β の 1 sd が ±28 % / ±49 % / ±82 %)。次元が 8 → 9 に増えるので K = 192 を推奨。
- 計算量:K を 2 倍にするとほぼ 2 倍。

## 事前登録の提案(結果を見る前に、全部報告する)
B 12、BUA 0.45、KS 0.7、V = joint-b14(= clbu045n8 と同じ)、IS 8 seed。
| 腕 | 設定 | K |
|---|---|---|
| A(対照) | W_NC 0、TAU 0 | 96(= clbu045n8) |
| NC1 | W_NC 1 | 96 |
| NC05 | W_NC 0.5 | 96 |
| T(τ*) | TAU = lml_rel 最大の τ(0.25 / 0.4 / 0.6 から、seed 0 の va で選ぶ) | 192 |
| NC1+T | W_NC 1、TAU τ* | 192 |
各腕:val ADD on P5(house halves、sel {0,1} / conf {2,3}、g は学習半分で)+ d6 ADD + d6 within の符号。J6 との相関(高いほど置き換え、低いほど追加の候補)。

## 実行
```
git show origin/loop-hattori:tools/hattori/jules_clx.py > docs/LOOP_jules/jules_clx.py
# jules の環境なら既定のパスのまま。box では DATA / JOINT_VA / JOINT_EV / OUTD / POOL / D6ROWS を指定。
for S in 0 1 2 3 4 5 6 7; do for M in va ev d6; do
  MODE=$M SEED=$S BETA=12 BUA=0.45 K=96 W_NC=1 python docs/LOOP_jules/jules_clx.py
done; done
# τ の選択(seed 0、va、ラベル不要):
for T in 0.25 0.4 0.6; do MODE=va SEED=0 BETA=12 BUA=0.45 K=192 TAU=$T python docs/LOOP_jules/jules_clx.py | grep lml_rel; done
```
出力名:`jcl_b12_bua0.45_nc1_s<seed>_<mode>.npy`、`..._tau0.4_...`(J6 と同じ規則に _nc / _tau が付く)。seed 平均は jules の既存の手順で。

## 動作確認(このコンテナ)
- 実データ(train / eval.npz)+ **ランダムな偽の joint ベクトル**、MODE=va、K = 32、4 コア:各 65〜85 秒。
- 回帰:W_NC 0、TAU 0 の出力は元の jules_cl.py と**完全一致**(最大差 0.0)。
- 拡張 1:不クリックのイベント 145,612 件を読み込み、c_u の中央値 6.94(偽ベクトルでの値)、最後まで動く。
- 拡張 2:TAU 0.4 で最後まで動き、lml_rel が出る。
- ベクトルが偽物なので within-AUC は 0.51 前後で、**効果の判定には使えない**。
