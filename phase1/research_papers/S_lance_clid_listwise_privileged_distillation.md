# Calibration-compatible Listwise Distillation of Privileged Features for CTR Prediction
- **Authors / venue / year:** Xiaoqiang Gui, Yueyao Cheng, Xiang-Rong Sheng, Yunfeng Zhao, Guoxian Yu, Shuguang Han, Yuning Jiang, Jian Xu, Bo Zheng (Alibaba) / WSDM 2024, arXiv 2312.08727 / 2023–2024
- **URL:** https://arxiv.org/abs/2312.08727
- **Topic lane:** snowball from PRR / RecSim (forward, level 2: lane (d) "slate-level features for pointwise CTR"; only paper found that keeps slate context OUT of the served model by design)
- **Licence / PDF stored:** link only

## 3-line takeaway
1. The other items on the same page are treated as *privileged features*: a teacher sees them, the pointwise student does not; standard pointwise privileged-feature distillation (PFD) ignores the page context and the teacher's within-page order.
2. CLID distils with a listwise loss over the items of the same page and proves a "calibration-compatible" property (the student's probabilities stay calibrated while absorbing the teacher's within-page ranking); common listwise losses (ListNet/ListMLE on raw logits) fail this property.
3. Gains come from ranking ability without hurting calibration — the exact trade-off that matters for a *global* AUC metric where cross-page calibration is scored together with within-page order.

## Relevance to our problem
Our within-event (slate-relative) terms are val-positive / public-negative three times (P6, P9, P10) and the slate-relative block is CLOSED. CLID offers the one route not yet tried: use the slate only at training time, as a teacher signal, and serve a pointwise model that never sees slate statistics. Our MNL slate transformer is already the natural teacher (its in-slate softmax encodes "how much better is this item than its nine neighbours for this user"); the LightGBM bags are the natural student. The calibration-compatible loss (soft labels from the teacher's conditional P(item | click, slate) mixed with the hard label, per slate) transfers the teacher's ordering into pointwise features without introducing a slate-dependent input whose distribution shifts between val and public.

## Testable in ≤3 h on our features?
**yes.** How: (1) 30 min: export teacher soft targets per training row: t = P_teacher(click_i | slate) and the slate-normalised q_i = softmax over the 10 slate logits (outside option removed). (2) 1.5 h: train one LightGBM bag with the *same pointwise feature set as the shipped bag* and target y' = (1−τ)·y + τ·t (τ ∈ {0.3, 0.5}) using cross-entropy with soft labels (LightGBM accepts float labels with `xentropy`); alternatively add a second bag regressing logit(q_i) and blend. Compare AUC per history bin on the house halves and the event-shuffle noise cost; the student is slate-free at inference so it cannot overfit event composition. (3) 30 min: Caruana blend with the student as a new member.

## Expected effect on global AUC and risk
0 to +0.0003 on global AUC; the slate information already reaches the blend through the teacher itself, so the increment is "pointwise model with better within-slate order" — small, and it may be fully redundant. Risk: medium — soft labels from a miscalibrated teacher move the student's level; mitigate by checking per-bin calibration of y' vs y before blending. Cheap to kill if negative on the halves.
