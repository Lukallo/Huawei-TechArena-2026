# 服部:日本語の上位解法から「単体モデルの強化」3 手(実装済み、box で 1 時間)(2026-11-04 UTC)

依頼元:Marsellus(08:05 UTC)。背景:P7 / P9 の検証期の利得はイベント間の上げ下げで、評価期に移らなかった。公開で効いたのは、Caruana 融合への新メンバー追加とモデル由来のオフセット。→ **新しいメンバー(単体モデル)を強くする手**を探す。

## 既にあるもの(重複を避けた確認)
- イベント内の全候補を同時に見るネット:SlateNet(`slatenet.py`、履歴エンコーダ + スレート Transformer)、osprey R84 / J26(`box/osprey_r84.py`、候補ごとの MLP → 候補間 self-attention 2 層 → 11 択 softmax)、DIN(`box/box4_r74_din.py`)、SASRec。
- LambdaRank と rank_xendcg:`rankgbdt.py`(xendcg 107 回、単体 0.80506、bag に 0.20 で +0.00004 = 誤差)、`rank_test.py`、`box/box3_r75_rank.py`。
- 候補内の相対特徴(max との差、平均との差、z、順位):`relfeat_test.py`、`stack_rg.py`、`pipeline.py` の cf_cos 系、GRID A(W 腕)。
- 経過時間・アイテム構成による重み付け:`reweight_exp.py`、B10(dead)。
→ 依頼の 3 つの例(全候補 Transformer、rank_xendcg、候補内正規化)は**すべて既にある**。そこで、DeNA の解法の中で**まだ入っていない細部** 3 つを、R84 に足した。

出典:RecSys Challenge 2024 優勝(チーム「:D」、DeNA)藤川和樹ほか「Enhancing News Recommendation with Transformers and Ensemble Learning」https://speakerdeck.com/kfujikawa/enhancing-news-recommendation-with-transformers-and-ensemble-learning (p.16-18)、村上直輝「JSAI2025 RecSysChallenge2024 優勝報告」https://speakerdeck.com/unonao/jsai2025-recsyschallenge2024-you-sheng-bao-gao (p.17-18)、コード https://github.com/k-fujikawa/recsys-challenge-2024-1st-place 。
DeNA の Transformer:impression 内の全 inview 記事を同時入力、トークン分類(BCE)、8 層・128 次元・4 head、**数値特徴に sinusoidal embedding**、**ユーザーあたり 3 impression / エポック(全体の約 25 %)で抽出**。単体で GBDT を +0.0047〜0.007 上回った。

## 実装:`tools/hattori/r84d_dena.py`(osprey R84 のコピー + 3 つのスイッチ、R84 と同じ FRAMES・出力形式・pool への対応づけ)

### 手 1:数値特徴の周期的(sinusoidal)埋め込み `PLR=1`
- 式:特徴 f の z 値(R84 と同じ signed-log1p → z → ±5 で切る)x_f に対し、
  e_f = ReLU( W_f · [sin(2π c_f1 x_f), cos(2π c_f1 x_f), …, sin(2π c_fK x_f), cos(2π c_fK x_f)] + b_f ) ∈ R^E、
  c_fk は学習(初期値 N(0, σ²))、W_f ∈ R^{E×2K} も特徴ごとに別。
  入力 = [e_1, …, e_F, x(元の値と欠損フラグ)] → R84 と同じ MLP(→256→d)。元の値を並べるのは、線形の経路を残すため(Gorishniy, Rubachev, Babenko 2022「On Embeddings for Numerical Features in Tabular Deep Learning」の PLR の考え方)。
- 既定:PLR_K = 8、PLR_E = 8、PLR_SIGMA = 0.3。σ は 0.1 / 0.3 / 1.0 の 3 点で十分。
- 狙い:R84 の MLP は z 値の滑らかな関数しか作りにくい。周期基底は、閾値的・多峰的な関係(例:経過時間、人気の帯)を少ない層で表せる。
- 偽データでの確認(非線形の項を入れて作ったもの、6 エポック):frame-val AUC 0.814(元)→ **0.841(PLR、σ 0.3)**、0.825(σ 0.1)。元の値を並べない版は収束が遅かった(2 エポックで 0.68)ので、並べる版にした。**偽データの数字は動作確認で、実データの効果は未知**。
- 計算量:1 バッチ 512×10×F×2K の sin/cos と einsum。F = 150 なら R84 の 1.3〜1.6 倍の時間の見込み。

### 手 2:ユーザーあたりの抽出の上限 `USAMP=k`
- 方法:エポックごとに、各ユーザーの学習イベントを最大 k 個だけ無作為に選ぶ(毎エポック選び直す)。フレームの `user` 列を使う(R84 は DROP していただけ)。OneCycle の総ステップ数は抽出後の件数に合わせた。
- 狙い:評価は「各ユーザーの最初のイベント 1 つ」で、全ユーザーが同じ重み。学習はイベント単位なので、活動量の多いユーザーに偏る。DeNA は 3 / エポックで約 25 % に絞り、**性能を落とさずに学習を速くし、ユーザー間の偏りを減らした**。
- 設定:k = 3(DeNA と同じ)。エポックあたりの件数が減るので、EPOCHS を 2 倍(16)にして総更新回数をそろえる。k = 1 / 2 も比較の価値あり。
- 既存との違い:B10 は融合の重み、reweight_exp は経過時間の重みで、**モデル学習のユーザー単位の重み付けはまだない**(grep で確認)。

### 手 3:候補ごとの BCE(トークン分類)`LOSS=bce` と、11 択との混合 `LOSS=mix`
- `LOSS=bce`:候補ロジット o_j に独立なシグモイド BCE(DeNA と同じ)。出力 = sigmoid(o_j)、no-click 頭は使わない。
- `LOSS=mix`:L = CE_11択 + BCE_W · Σ_j BCE(p_j, y_j)/10、p_j = softmax(o_1..o_10, o_nc)_j(既定 BCE_W = 0.5)。
- 狙い:11 択の CE は「イベント内の取り分」と「クリックなしとの比」を学ぶが、評価は**全行を通した全体 AUC**。BCE を足すと、行ごとの確率の水準(イベント間の較正)を直接押す。P7 / P9 の失敗はイベント間の上げ下げだったので、**メンバーのイベント間の較正を良くする**方向は試す価値がある。BCE 単独は、11 択の構造を捨てるので弱い可能性が高い(比較用)。

## box での試し方(1 時間)
R84 の既存の FRAMES(box6 / box1 の `r84v_` 系、val は C4)で seed 0 を 4 本並列。
```
git show origin/loop-hattori:tools/hattori/r84d_dena.py > tools/hattori/r84d_dena.py
export FRAMES=<R84 の val フレーム> N_THREADS=12 SEED=0
EPOCHS=8                    python tools/hattori/r84d_dena.py   # 対照(= R84、出力 r84d_val_seed0)
EPOCHS=8  PLR=1             python tools/hattori/r84d_dena.py   # 手 1(r84d_plr_val_seed0)
EPOCHS=16 USAMP=3           python tools/hattori/r84d_dena.py   # 手 2(r84d_us3_val_seed0)
EPOCHS=8  LOSS=mix          python tools/hattori/r84d_dena.py   # 手 3(r84d_mix_val_seed0)
```
判定(この順で):
1. 単体の pool 順の val AUC が対照より上か(seed 0 同士;R84 の seed 間の差は ±0.0003 程度のはずなので、+0.0005 以上を目安に)。
2. 上なら、P5 の 19 メンバーの Caruana に **box6_r84s4 との入れ替え**と**追加**の両方を、box2_combo.py の honest(入れ子)で測る。公開で効いたのはこの経路。
3. 通った手を組み合わせ(例:PLR=1 USAMP=3 LOSS=mix)、seed 4 本で bag してメンバー化。final は `MODE=final`(R84 と同じ、C7 フレーム)。

## 動作確認
torch 2.15 / polars 2.1 の CPU 環境で、偽フレーム(train 2 区切り × day / first、val 2,000 イベント、特徴 20 + 欠損)で 6 通り(対照、PLR、USAMP=3、bce、mix、全部入り)とも学習から frame-val の保存まで通った。最後の pool への対応づけ(`adx/pool_rg`、`train.csv`)は box にしかないので、ここでは未確認(元の R84 と同じコード)。
