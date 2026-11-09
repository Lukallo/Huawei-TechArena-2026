# 日本語情報源の調査(服部、2026-11-04 UTC)

対象:華為 TechArena 2026 第1フェーズ(10 候補 + 「クリックしない」の 11 択、全体 ROC AUC)。
方法:Web 検索と、web-fetch によるページ本文の読解(スライドは字幕・テキスト層のみ。図表の画像は読めていない)。
読めなかったもの:ACM DL の論文本文(403)、OBP の `synthetic_slate.html`(404)、Kaggle の議論ページ(過去ノートと同じく描画されない)。再試行はしていない。

## 総括(先に結論)
- 日本語の情報源から、**私たちの生成メカニズム(11 択多項ロジット + ユーザー固有の非クリック定数 + 8 次元単位球)に直接つながる新しい事実は見つからなかった**。日本語の推薦コンペ記事の多くは MAP@K や impression ごとの AUC を扱っていて、**全ユーザーを通した全体 AUC 向けの事後補正(ユーザー別オフセット、キャリブレーション)を書いたものは見つからなかった**。
- 小さな手がかりになるものは 3 系統ある:(1) RecSys Challenge 2024 優勝(DeNA)の「検証期間込みの再学習」と「段階的なアンサンブル」、(2) ZOZO の Open Bandit Pipeline(OBP)の合成データ生成式(露出方策の形)、(3) KDD Cup 2020 Debiasing 優勝(美団)の「ユーザー活動量ペナルティ」。

---

## 1. RecSys Challenge 2024 優勝解法(チーム「:D」、DeNA)

- 出典:
  - 藤川和樹ほか「Enhancing News Recommendation with Transformers and Ensemble Learning」スライド、2025-03 — https://speakerdeck.com/kfujikawa/enhancing-news-recommendation-with-transformers-and-ensemble-learning
  - 村上直輝(kami)「JSAI2025 RecSysChallenge2024 優勝報告」、2025-05 — https://speakerdeck.com/unonao/jsai2025-recsyschallenge2024-you-sheng-bao-gao
  - コード:https://github.com/k-fujikawa/recsys-challenge-2024-1st-place (README は実行手順のみ。重みの数値はない)
  - 論文(未読、ACM DL 403):RecSys Challenge '24, pp.42-47, doi:10.1145/3687151.3687160
- 課題の形:1 impression に複数の候補記事、ユーザーは通常 1 つクリック。**私たちと最も近い日本人上位解法**。ただし指標は impression ごとの AUC(を平均したもの、と私は理解している。スライドには「AUC」としか書いていないので未確定)。全体 AUC ではない点に注意。
- 要点:
  1. **静的なアイテム ID を使わない**(学習期間の人気を覚えて過学習する)。代わりに時間関連特徴量と履歴との類似度。
  2. **候補集合(inview)内で正規化・順位化した特徴量**:同一記事の履歴内出現回数の log とその inview 内順位、公開時刻の inview 内順位、履歴トピック重なり率の順位、前後 5 分に全ユーザーの行動で出た記事の頻度を inview 内で正規化したもの。
  3. **リーク(テスト期間の情報)の寄与が支配的**:短期人気(数分単位)を外すと test AUC が −0.018、テスト impression の情報をすべて外すと −0.117。
  4. モデル:impression 内の全候補を同時に入れる Transformer(8 層・128 次元・4 head、BCE、各候補をトークン分類)、LightGBM/CatBoost(impression をグループにした LambdaRank、学習データは全体の 20% だけ)。
  5. **3 段階のアンサンブル**:第1段で 3 モデル → 第2段で「LightGBM スタッキング」と「Optuna で重みを決めた加重平均」を**両方**作る → 第3段で両者を単純平均。最良単体 0.8864 → アンサンブル 0.8924(+0.006)。
  6. **検証で決めたハイパーパラメータ・反復回数のまま、検証期間を含めて再学習**:アンサンブルの test が 0.8827 → 0.8924。ニュースの鮮度が理由とされる。
- 私たちにとっての意味:
  - (2) 候補内の順位化・正規化特徴量:**既にある可能性が高い**(`rankgbdt.py`、`rank_exp.py` など LambdaRank 系もある)。
  - (3) 短期人気:私たちのシミュレーターは時間変化なし、表示に嗜好情報ほぼなし、なので**効かない見込み**。過去ノートでもアイテムの時間変化は「dead」。
  - (5) 「スタッキング出力」と「加重平均出力」を最後に単純平均する:**30 分で検証可能**。現在のランク融合(P5 系)の出力と、同じ入力列で学習した LightGBM スタッカーの出力を作り、両者のランク平均を同じ選択/確認の半分割ゲートにかける。
  - (6) 全期間での再学習:私たちのデータは静的なので鮮度の利得はない。データ量の分だけ効く可能性。**既に最終学習を全期間で行っているかを確認するだけでよい**(5 分)。

## 2. 村上直輝(kami)「n=1 の推薦系コンペの戦い方」

- 出典:https://speakerdeck.com/unonao/n-equals-1-notui-jian-xi-konpenozhan-ifang 、2024-07(関西 Kaggler 会)。atmaCup #16、RecSys Challenge 2024、atmaCup #15 を例にしている。
- 要点:
  - LambdaRank をユーザー(または impression)単位のグループで使う。「binary のほうが良いこともあるが、lambdarank のほうが良いことが多い」「rank_xendcg も試す価値あり」。
  - 候補生成で正解を取りこぼした行も学習データに残す。
  - 他モデルの予測を特徴量にするときは、時間情報があれば時系列分割で未来の予測を使わない。
  - RecSys Challenge 2024 では学習データを 20% 程度にしても性能はあまり変わらなかった。
- 私たちにとっての意味:
  - LambdaRank と rank_xendcg:LambdaRank は既にある。**rank_xendcg は未確認**。ただし全体 AUC はユーザー間の順位も含むため、グループ内ランキング損失だけではユーザー間の較正が崩れる。単体ではなく融合の 1 列としてなら 30 分で試せる(`rankgbdt.py` の objective を `rank_xendcg` に替えて同じゲートへ)。

## 3. atmaCup #16(リクルート共催)2 位解法

- 出典:senkin13「atmaCup #16 in collaboration with RECRUIT 2nd place solution」、2024-01 — https://speakerdeck.com/senkin13/atmacup-number-16-in-collaboration-with-recruit-2nd-place-solution (検索結果の要約のみ。本文は未読)
- 要点:学習とテストでアイテムの出現分布がずれる(データドリフト、未知アイテム)。対策として**テスト期間のログの重みを上げる**、**特徴量を学習とテストで別々に正規化する**。
- 私たちにとっての意味:評価行は「各ユーザーのカットオフ後の**最初の**イベント」なので、学習行全体とは分布が違う(例:履歴長、直前クリックからの経過時間)。**「評価に似た学習行(各ユーザーの区切り後最初のイベント)」の重みを上げる**のは既に検討済みかもしれない(`reweight_exp.py`、`adv_val.py` がある)。新規性は低い。

## 4. ZOZO / 半熟仮想 Open Bandit Pipeline(OBP)の合成データ生成器

- 出典:Saito, Aihara, Matsutani, Narita「Open Bandit Dataset and Pipeline」NeurIPS 2021 Datasets & Benchmarks — https://arxiv.org/abs/2008.07146 ;ソース https://zr-obp.readthedocs.io/en/latest/_modules/obp/dataset/synthetic.html 、https://raw.githubusercontent.com/st-tech/zr-obp/master/obp/dataset/synthetic_slate.py (前半のみ逐語確認)
- 生成式(逐語確認した部分):
  - 文脈 x ~ N(0, I)。行動はワンホット。
  - 期待報酬(logistic):q(x,a) = sigmoid(x·c_a + b_a)、c_a ~ U(0,1)^d、b_a ~ U(0,1)。
  - 露出方策(`linear_behavior_policy`):π(a|x) = softmax_a(x·c + b_a)、**c は全行動で共通**。したがって**文脈項は softmax で打ち消し合い、方策は実質アイテム定数 b_a だけで決まる**(文脈に依存しない人気度方策)。逆温度 β のような引数は `synthetic.py` にはない。
  - スレート版:方策のロジットから**逐次・非復元の softmax 抽出**(Plackett–Luce)で len_list 個を選ぶ(`is_factorizable=False` が既定)。
  - クリックモデルは `None` / `pbm`(θ(k) = (1/k)^η)/ `cascade` のみ。報酬構造は `independent`、`cascade_additive`(既定)、`standard_additive`、`cascade_decay`、`standard_decay`(h(d)=exp(−d) または 1/(d+1))。
  - **「クリックしない」外部選択肢や多項ロジット選択は OBP にはない**。各スロットは独立なベルヌーイ(または前のクリックで割り引く)。
- 私たちにとっての意味:
  - 私たちのデータは「1 イベント最大 1 クリック」なので、OBP のクリックモデルそのものではない。生成器の候補としては RecSim 系(既に `research_notes/Spherical taste click model research/simulators.md` にある)のほうが近い。
  - ただし**露出方策が OBP 型(共通係数で文脈が消える線形 softmax を逐次非復元抽出)なら、「表示内容に嗜好情報がほぼない」という観察とぴったり一致する**。**30 分で検証可能**:方策ごと(既に分けている露出方策ごと)に、アイテム別の重み w_i を Plackett–Luce で最尤推定し、(a) スレート内のペア共起頻度が PL の予測と合うか、(b) w_i が私たちの推定アイテムベクトルやクリック率と相関するか、を見る。合えば露出側はもう掘る必要がない(打ち切りの判断材料)。合わなければ、露出に残る構造(ユーザー依存成分)があるという新しい手がかり。

## 5. 清水・田中・岸本・清原・野村(サイバーエージェント AI Lab)・齋藤「Effective Off-Policy Evaluation and Learning in Contextual Combinatorial Bandits」RecSys 2024

- 出典:https://arxiv.org/pdf/2408.11202 (検索結果のみ。本文は未読)。サイバーエージェントの発表 https://www.cyberagent.co.jp/news/ 系列。
- 要点(私の既知知識、未検証):組合せ行動(候補集合)の報酬を「主効果 + 残差」に分解して OPE の分散を下げる(OPCB)。
- 私たちにとっての意味:11 択多項ロジットでは、ある候補のクリック確率は**同じ表示の他の 9 候補**(分母)に依存する。これは私たちの 11 択ニューラルネットと事後予測が既に扱っている。**既にある**。

## 6. 安井翔太・成田悠輔ほか「Debiased Off-Policy Evaluation for Recommendation Systems」RecSys 2021(サイバーエージェント)

- 出典:https://www.cyberagent.co.jp/news/ (採択発表、検索結果のみ)
- 意味:露出方策が既知/推定可能なときのオフポリシー評価。私たちのタスクは評価行の予測なので直接は使わない。**関連性低**。

## 7. KDD Cup 2020 Debiasing 優勝(美団、aister)

- 出典:Tencent Cloud の中国語解説 https://cloud.tencent.com/developer/article/1848291 ;https://github.com/aister2020/KDDCUP_2020_Debiasing_1st_Place (検索結果の要約のみ。日本語の記事は見つからなかった)
- 要点:クリック共起から i2i グラフ(時間で重み付け)を作り、辺の重みに**アイテム人気ペナルティ**と**ユーザー活動量ペナルティ**(活発なユーザーの共起は 1 クリックあたりの重みを下げる、ItemCF の IUF と同型)を入れる。候補を LightGBM でランキング。
- 私たちにとっての意味:「ユーザーの活動量で嗜好の鋭さを調整する」という問いへの、日本語圏・中国語圏で唯一見つかった具体例だが、これは**i2i 共起の重み付け**であって、ユーザー嗜好ベクトルの集中度の調整ではない。共起特徴量は過去ノートで「covered, weak」。**新規性は低い**。

## 8. その他(アンサンブルの小技)

- bizyu(Zenn、2022-11、TPS May 2022 9 位)https://zenn.dev/bizyu/articles/5e7dae75dcbc06 :同一モデルを 10 個の seed で学習し `scipy.stats.rankdata` で順位化して平均。私たちのランク融合と同じ考え方で、**既にある**。
- mina_moto(Zenn、2022-12)https://zenn.dev/mina_moto/articles/6ff668f34fa557 :H&M・Elo・Instacart のまとめ。Instacart の「None(何も買わない)を別に予測する」と期待 F1 最大化による出力数の決定。11 択の「クリックしない」を別モデル化する発想と同じで、**既にある**(ユーザー固有の非クリック定数)。

## 9. 見つからなかったもの(探したが無かった)

- 日本語での「全体 AUC 向けのユーザー別オフセット・キャリブレーション」の解法記事(Qiita・Zenn・SpeakerDeck)。
- LINE ヤフー/メルカリの技術ブログで、シミュレーターの具体的なパラメーター(β、温度、次元)を書いたもの。
- RecSim の `no_click_mass` を解説した日本語記事(英語側は既に過去ノートにある)。

---

## 最も試す価値のある 3 つ

1. **OBP 型露出方策の Plackett–Luce 検定**(4 節)。方策ごとにアイテム重みを PL で推定し、ペア共起の適合度と、重みとクリック側パラメーターの相関を見る。所要 30 分。期待される利得は AUC ではなく「露出側をこれ以上掘るかどうか」の打ち切り判断。もし PL が合わずユーザー依存の成分が見つかれば、新しい特徴量の源になる。
2. **最終段で「スタッキング出力」と「加重平均出力」を単純平均する**(1 節 (5)、DeNA の第 3 段)。現在の融合結果と、同じ入力列の LightGBM スタッカー(または `rank_xendcg` の 1 列を足したもの)をランク平均して、既存の選択/確認の半分割ゲートにかける。所要 30 分。DeNA では +0.006(ただし単体同士の差が大きい状況)。私たちの規模では +0.0001〜0.0003 程度が現実的な期待値。
3. **最終モデルが全期間(検証に使った最後の期間を含む)で、検証で決めた反復回数のまま再学習されているかの確認**(1 節 (6))。所要 5〜10 分。既にそうなら何もしなくてよい。なっていない成分があれば、その成分だけ全期間で学び直す。
