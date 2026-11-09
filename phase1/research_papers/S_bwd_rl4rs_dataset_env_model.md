# RL4RS: A Real-World Dataset for Reinforcement Learning based Recommender System
- **Authors / venue / year:** Kai Wang, Zhene Zou, Minghao Zhao, Qilin Deng, Yue Shang, Yile Liang, Runze Wu, Xudong Shen, Tangjie Lyu, Changjie Fan (NetEase Fuxi AI Lab — NOT Huawei) / arXiv 2110.11073 (SIGIR'23 resource track) / 2021–2023
- **URL:** https://arxiv.org/abs/2110.11073 (HTML: https://arxiv.org/html/2110.11073)
- **Found via:** seed (agent D); backward refs followed: → Chen et al. ICML'19 GAN user model (1812.10613), → SlateQ (1905.12767), → Virtual-Taobao (1805.10000), → Bai et al. NeurIPS'19 IRecGAN (1911.03845)
- **Topic lane:** 5 choice-model / simulator inversion (2 slate/exposure)

## 3-line takeaway
1. Data: 9-item slates (3×3 grid, "left to right top to bottom"), label = per-item 0/1 purchase × item price; a session is up to 3 refreshes; >5 items bought per session on average — a multi-click, price-weighted setting, structurally unlike our ≤1-click slates.
2. The "environment simulation" is NOT a parametric choice model: it is a supervised user-response network (DNN / Wide&Deep / GRU4Rec / DIEN / Chen-2019 adversarial user model) trained on logged slates with three heads — slate-wise multi-class (which item), item-wise binary (click or not), item-wise rank — and the best (GRU4Rec/DIEN) reach item-wise AUC 0.91; the paper then notes reward-prediction error stays high ("inconsistency between classification objectives and reward estimation").
3. Exit behaviour is simulated by padding each session to fixed length with all-zero labels; user state = 42-dim portrait + 64-dim click history; no outside-option utility, no latent-taste generator, no exposure model is described.

## Relevance to our problem
Low as a generator template: RL4RS is a real log, not a simulator, and the learned environment is a plain pointwise/listwise classifier on side features we do not have. Two transferable observations: (a) the authors found pointwise item-wise BCE heads and slate-wise softmax heads give nearly identical AUC on the same slates (0.913 vs 0.907 item-rank AUC), i.e. on logged slate data the choice of pointwise vs MNL head is a second-order effect compared with the user-state representation — consistent with our experience that within-slate normalisation does not transfer; (b) the "pad with all-zero labels to represent exit" trick makes the simulator treat *no-response events as informative negatives for the state model*, which is the only place RL4RS touches the no-click question. The useful content of this seed is its reference list (Chen 2019 adversarial user model, SlateQ, Virtual-Taobao), summarised separately.

## Testable in ≤3 h on GBDT + posterior-taste features?
**no** (nothing new to test from this paper itself; see B_D_gan_user_model_chen2019.md and B_D_ccf_per_user_reserve_utility.md for the lanes its references open). The one zero-cost check it suggests: confirm that our LightGBM "user history" block includes **no-click events** (count of prior events without a click, count of prior exposures of this item's exposure group that went unclicked), not only clicked items — RL4RS's zero-padded exits are exactly this kind of negative.

## Expected effect on global AUC and risk
~0 directly. Dead end as a generator analogue (real e-commerce log, multi-purchase, price-weighted reward, Netease not Huawei).
