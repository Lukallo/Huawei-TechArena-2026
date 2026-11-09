# Round 5, angle 2: other teams' public material (30 Oct 2026)

Method: `gh search repos` for techarena / "huawei ctr" / team names (Cybots, Triple T), GitHub code search for
`history_item_ids`, web searches (standard and extended). Every repo below was opened unless marked otherwise.

**No public material from any team above us was found.** That includes What?!, TU Dublin, Cybots, Triple T and the
0.832–0.833 band. Searches for "cybots" and "triple t huawei" return only unrelated robotics repos. Nothing from LinkedIn,
Medium or Reddit turned up. Discord is not searchable from here.

| Repo | Team / score | Method (read) | Anything new for us? |
|---|---|---|---|
| https://github.com/jancastachova/techarena2026-atu | ATU, public 0.81584, then 0.81807 (commit 23 Oct) | Matrix factorisation (MF) built from history only, with no user embeddings, plus LightGBM. Their gains: MF seed averaging (+0.019), past clicks as extra MF examples, full click history instead of the last 20 (+0.007), other clicks as context (+0.008), one tied vector per item (+0.003). Failed for them: recency, lambdarank/xendcg, slot position, a choice-model loss (−0.0005: "LightGBM had already rebuilt the one-pick-per-event structure") | No. We already use the full click log (`taste_exp.py` uses `P.L_u`/`L_i`), tied vectors and seed bags |
| https://github.com/Ife-Ojo/Huawei-CTR-Shared-Baseline | "Phase 15C", board 0.810459 (repo created 29 Oct) | LGB/XGB/CatBoost blend on 98 features, a specialist for short histories, an event-intent classifier q(has click) multiplied by a within-slate softmax, a bilinear Procrustes metric on SVD64 | No. Same decomposition as ours, weaker |
| https://github.com/Engr-Riaz-Ahmad-Butt/techarena-ctr-prediction | board 0.809189 (V18) | Staged features: exposure-adjusted user profiles (V6, +0.04 local), "exposure-aware ALS" plus trees (best local 0.8215 on 26 Jan) | No. Exposure-aware ALS is ExpoMF-like, which is closed |
| https://github.com/H1di/Huawei-Hackaton-2026 | no score | As-of counters, CTR, validation tooling (README in Russian) | No |
| https://github.com/viktoriiabielhrad1/Huawei_TechArena-CTR-Challenge | TU Dublin student, starter-level | Webinar notes and timeline; an XGBoost plan | Timeline only |
| https://github.com/ShushantaTUD/TechArena-Hackathon | TU Dublin, starter | `INSTRUCTIONS.md` (the official Phase 1 text), `train_lgbm_mf_history.py` | Official text matches ours |
| https://github.com/Ife-Ojo/Huawei-TUDers | starter | `CONTEXT.md` only | No |
| https://github.com/abraham0-alt/Huawei_test-run | EDA (29 Oct) | EDA: 6.29% row CTR, 37.10% no-click events, repeat-candidate CTR 29.31% vs 5.68%, 2.74% eval users unseen in train, rowid/scan order uninformative | Confirms our numbers |
| https://github.com/DavidWorkGitHub/Hackathn-Transcrpt | TU Dublin team archive | Webinar transcript, FAQ, platform chats (see `01_generator_source.md`) | Selection rules, FAQ wording |
| https://github.com/rickyyyy-bit/TechArena-Huawei | n/a | A career-simulation agent: a different TechArena track | No |
| github.com/Mai1333/Huawei-Tech-Arena-2026-Hackathon | n/a | 404 when opened | n/a |

Recent commits (last 48 h, checked with `gh api repos/.../commits`): Ife-Ojo baseline (29 Oct, docs), viktoriia (29 Oct,
a validation script), abraham0-alt (29 Oct, scaffold). None from a high-scoring team.

## Reading of the new board (inferred)

Jumps of +0.003 to +0.005 in about 36 h at four teams, ending in a tight 0.8320–0.8331 band, are not visible in any public
source. Possible explanations, in rough order of prior:
1. A shared **method** idea passed around privately (Discord, or a common course or university group: TU Dublin has
   several teams). Nine teams converging near one value fits one recipe better than nine independent discoveries.
2. **Cross-team blending** of submissions. The organisers name this as something they police ("bypass their submission
   limits by collaborating", webinar about 35:08). If it is happening, the band is a blend ceiling, not a model ceiling.
3. A **structural lever** we have not found. See `05_board_jump_candidates.md` for what could be worth +0.004 and the leak audit.
