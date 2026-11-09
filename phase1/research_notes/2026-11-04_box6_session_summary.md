# box6/osprey session summary — 2026-11-04 (R136 / R45 / R163 / R166 / R170 / R171 / R172)

Consolidated record of the work done in this session, the evidence files, and the open threads.
All paths are relative to the repo root. Large generated data (`box/work/…`) stays untracked by design;
the scripts, provenance notes and the selected logs below are committed.

## R136 — twin-v6 generator calibration and oracle
- **Component oracle** on the 8 calibrated quality twins (`box/work/twin6q`, `twin6q_s{7,8,9,18,19,20,21}`; has .629, Vhat cos .833):
  `t_b14_max` event .6531 true vs .6061 est (+.0470), `gA5` row .8307 vs .7466 (+.0841), `pt3s2` .6868 vs .6016 (+.0851),
  `s2pt` .8671 vs .7765 (+.0906), `bu03` .8841 vs .7976 (+.0865), `ixnact` .5615 vs .5728 (−.0113).
  Script `box/box6_b176_oracle8.py`, table `research_notes/2026-11-04_box6_b176_oracle8.tsv`.
- **Anti-decay Rocchio (R153 anti10)** is a *worse* estimator on the static twin (gA5 .7329 vs .7373; t_b14_max .6054 vs .6084;
  pt3s2 .5958 vs .6003; s2pt .7683 vs .7755) → the real +3.5e-5 ADD is the old-vs-recent taste difference (drift), not a better estimator.
  Script `box/box6_anti10_oracle.py`.
- **User vs item decomposition:** gA5 truth .8096; true-U/est-V .7658 (item loss .0438) vs est-U/true-V .7789 (user loss .0307);
  t_b14_max .6558 / .6297 / .6292. Item-side estimation costs as much as user-side.
  Script `box/box6_b176_oracle8_decomp.py`, table `research_notes/2026-11-04_box6_oracle_decomp.tsv`.
- **Sensitivity curve:** component AUC vs taste cos (both sides) ≈ +0.02 gA5 / +0.01 t_b14_max per +0.05 cos;
  at cos .833 there is ~.05 gA5 / ~.03 t_b14_max estimator headroom. Script `box/box6_b176_sensitivity.py`.
- **State-v6:** empty-history outside constant now calibrates (empty .446-.453 vs real .429) but the click/miss state
  overshoots persistence (.145-.161 vs real .085) and ruins the residual autocorrelation → v6q is the valid twin.
  Script `box/box6_twin6s.py`, `box/box6_mini_fidelity.py`, table `research_notes/2026-11-04_box6_state_v6_fidelity.tsv`.
- **R45 posterior-predictive ladder: DEAD on real data.** Real C4 chain at 7500: PP taste is worse on every component
  (gA5 .7327 vs .7543; t_b14_max .5909 vs .6037; pt3s2 .5929 vs .6107; s2pt .7528 vs .7786; bu03 .7507 vs .7800);
  predictive harness POINT .82042 → POINT+PP .82112 (+.00070, equal to the `ni` count control +.00075). The twin harness gain
  was +.024 / +.027 / +.026 on 3 seeds — a generator self-consistency artifact (the v6 generator is the same MNL class as the chain).
  Scripts `box/box6_r45_cos.py`, `box/box6_r45_b176_auc.py`, `tools/loop/mg_r45_score.py`; tables
  `research_notes/2026-11-04_box6_r45_{twin,real}_components.tsv`.
- **R163 more frames:** 6 half-day frames on box6_j26k24r18gs4: val bag .81691 vs .81782; true-swap [0 0 0 0]e-6, confP .42 → FAIL.
  Mapper `box/box6_r163_map.py`.

## R84d — DeNA PLR trick
- `box/box6_r84d_dena.py` (hattori `tools/hattori/r84d_dena.py` @3b5ccf0 + one-line rowid-map patch, sha256 a3ba2ea9…).
- USAMP=3 arm dead (.80403/.76359/.78324 vs r84s4 .81370). PLR at E8 overfits (.775); **PLR EPOCHS=2 standalone .8149**
  (fresh seeds 4-7 bag .81492/.81495; +.00125 over r84s4, Spearman .988) — but the pre-registered true-swap on P5 failed
  (seed 0 P .806; seeds 1-5 all positive ~+1.5e-5, 1/6 pass) → closed per rule. Provenance + logs:
  `research_notes/2026-11-04_box6_r84d_e2_provenance.md`, `..._r84d_e2_logs/`.

## R166 — kitchen-sink member
- GBDT on K24 141 + expo/G6/L14 156 = 297 cols, 4 seeds: val bag A .81738 / B .81740 (pool .81741/.81743).
  True-swap on P5 DEAD (seed 0 mean −4.9e-6, P .244; seeds 1-5 fail). Script `box/box6_r166_lgb.py`.
- A K24 C6 cache and inputs (`box/work/i2c_r18g_d6`, `box/work/osp_r10/mx_a_d6*`) were later reused for R171/R172.

## R170 / R171 — two-origin weights (box6 members at C3 and C6)
All four box6 members rebuilt at the C3 origin (VAL_DAY=3, cuts d1/d2) and the C6 origin (VAL_DAY=6, cuts d1-d5), identical
recipes/bags, and audited/cleared:
| member | C3 md5 | C6 md5 |
|---|---|---|
| box6_j26k24r18gs4 | 7a967fb8 | ab62daca |
| box6_mnlx_g6k20s23 | f346f10c | 9a10212d |
| box6_j26k20a | 8eafb593 | b59fa599 |
| box6_r84s4 | dd32562c | cb40329d |
- C3 scores in `box3_c3_rows` order (349,120 rows, labels asserted == box3_c3_y); C6 scores in `box5_d6_rows` order
  (351,380 rows, labels == box5_d6_y). Tie rows (110 at C3, 80 at C6) median-filled on the restricted r84v frames.
- Scripts: `box/box6_r170_c3_inputs.py`, `box/box6_r170_c3_score.py`, `box/box6_r171_c6_score.py`, `box/box6_r84_c3.py`,
  `box/box6_r84_c6.py`, `box/box6_r170_r84_bag.py`. R170 was later judged NOT a candidate (box3/vincent/butch).

## R172 — synthetic pretraining (per-origin twins)
- **Generator** `box/box6_r172_twin.py` (CUT-parameterized `box6_twin6.py`: real events restricted to `e_ts < TWIN_CUT`
  as a sorted prefix with asserts; eval history removed; all calibration windows < cut; generator V = the C4 ft file
  `ft_c1737676800_k14_r0.4_c0.35_e8.npz`, md5 0ae5729d, fit < C4 hence < every cut; CUT recorded in the json).
- **Formatter** `box/box6_r172_fmt.py` (Marla's exact train.npz keys; **strict-ts histories**: a click enters the history
  only if `h_ts < e_ts`; the earlier same-ts tie bug is fixed — 0 ties now; 10-row event blocks asserted).
- **Origins** C4=1737676800 (va), C6=1737849600 (d6), C7=1737936000 (ev); QS .23 / QRHO .12; seeds 0-7;
  events per seed 392,831 / 588,873 / 686,824; window T0..cut.
- **Corpus on box-results-3** (train.npz): box6 seeds 0-3 md5s
  c4: 9a2764ff / 8e99a383 / 04108b49 / e8417409; c6: cec9131f / b927cee9 / bd4a6c8d / 2268b5b3;
  c7: 92711b81 / 6e87439f / c36c1b3d / 562b7eea. box5 seeds 4-7 md5s posted by box5 (c4_s4 de3e0007 … c7_s7 b7c19107).
  (box6's s0-3 files are the pre-fix fmt; Marla's loader drops the ~1e-4 same-ts entries. The post-fix local dirs c4_s6,
  c4_s7, c6_s7, c6_s4, c7_s6, c7_s7 have 0 ties.)
- **Item vectors** per cut: `sphfit_c{CUT}_k24_r172.npy` (generator true V degraded to mean cos .833 with truth):
  C4 aca200de, C6 40ea8466, C7 be75fff8.
- **Replica 2 arm (box6, seeds 4-7)**: twin dirs c4_s6,c4_s7 / c6_s7 / c7_s6,c7_s7; trainer `box/fableB_np11.py` at commit
  6a9610f, md5 **ba8b19c0**; pretrain events 253,446 from 2 twins; MAXEV 8, NTOK 101, EPOCHS 4 (+2 pretrain), NT 24.
  Paired control with the same file (`box/fableB_np11_at6a9610f.py`, md5 ba8b19c0), PRETRAIN unset, seeds 4-7, va→d6→ev,
  TAG=fableB_np11ctl6 (`box/drivers/box6_r172_control.sh`).
- **Box5-arm control (55d6e08, md5 a37e48b3) d6+ev legs** run by box6: `box/fableB_np11_at55d6e08.py`, seeds 0-3, TAG=fableB_np11ctlH.
- Box5's paired val read: pt bag .80638 vs control .80608, **+0.000301, P 1.000, every seed positive** → pretraining is a real
  standalone gain; the blend gate (5 legs) is the decider. Replica-2 d6 uses one twin (c6_s7) — recorded; c6_s4 is generated as
  the spare for a 2-twin d6-only re-run.
- The first 13:36 launch of replica 2 silently ran as a control (stale driver: `PRETRAIN_*` env never reached the trainer,
  MAXEV 16/6 epochs); caught and killed before any output; relaunched 13:53 with the correct driver. Marla added guards
  (driver greps 'pretrain events', bag script asserts n_pretrain_events > 0).

## Key artefacts
- Scripts: `box/box6_b176_{oracle8,oracle8_decomp,sensitivity,anti10_oracle,perday_lean3}.py`, `box/box6_mini_fidelity.py`,
  `box/box6_r45_{cos,b176_auc}.py`, `box/box6_r163_map.py`, `box/box6_r166_lgb.py`, `box/box6_r84d_dena.py`,
  `box/box6_r170_c3_{inputs,score}.py`, `box/box6_r171_c6_score.py`, `box/box6_r84_c{3,6}.py`, `box/box6_r172_{twin,fmt}.py`,
  `box/drivers/box6_r172_control.sh`.
- Logs: `research_notes/2026-11-04_box6_session_logs/` (selected R136 oracle/grid, R84d, R166, R170/R171, R172 generator/fmt/
  arm/control logs). Full run directories remain under `box/work/`.
- Open at session end: R172 replica-2 arm/control running (va done 14:52-14:57; d6/ev in flight); box5 bags at 15:20 and the
  box3 5-leg gate follows. R170/R171 are complete but R170 was judged not a candidate. P10 is the live board candidate.
