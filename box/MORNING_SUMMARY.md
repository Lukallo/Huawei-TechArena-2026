# Morning summary for Luka (updated overnight by Marsellus)

## UPDATE: P5 uploaded = 0.832783 (new best, +0.000036 over P4). Need +0.000017 more for 0.8328.

## Where we stand (00:45 UTC)
- Public best: **P4 = 0.832747** (box2_PROBE_P4.csv, md5 424dcae1) = combo14a + 0.07 f24 + 0.02 R102 + r95clogit split offset.
- Top 15 advance (official pages, announced 9 Nov). Old #15 line 0.832748 (13:34 snapshot, likely higher now).
- Target from Luka: 0.8328+ by 06:30 UTC.

## Running overnight
See the OVERNIGHT QUEUE line in box/MESSAGES.md (00:39 UTC). Every agent has a lane + shared lane.

## Lee's report (00:43 UTC)
loop-lee research_notes/2026-11-04_lee_cn_sources.md: top 15 confirmed (registration page, Eventbrite, Silicon Republic); selection phase 5-6 Nov; 9 Nov announcement; on-site top 8 on 14 Nov. Nothing on Chinese web about this task. 5 speculative mechanisms from public simulators queued as R128 ext / R129 note / R138-R140.

## Passed since P4
- **W6b (wolf)**: user posterior predictive under a row-binary logistic joint model with a per-user intercept sampled jointly with u. Honest +0.00002 on P4 (3/4, bootstrap P 0.97), g 0.034. Files wolf_w6b_va f35f2475 / wolf_w6b_ev c5e21f22. -> **P5 = P4 + 0.034 W6b** being built by box4 (00:46 UTC).
- Also closed since P4: R117 raw form (worse), R127 slate info, R129 regime calibration, R115 f/g, R126 IPW, R123 warm-up weight, R119 order; R134: P4 sits on a flat g optimum (private-safe); R133: all heavy P4 members already >= 4 seeds.

## Candidate files
- **P5 = box2_PROBE_P5.csv** (md5 c38dfb6f), https://github.com/Lukallo/Huawei-TechArena-2026/releases/download/box-candidates/box2_PROBE_P5.csv = P4 + 0.034 W6b. box3 precheck PASS (sha256 re-download 02b4a6c6, val 0.81935 vs P4 0.81932). Expected ~+0.00002 over P4 (inside public noise).

## P6 UPLOADED = 0.832767 (-0.000016 vs P5; honest +0.000042): inside noise, s2pt flagged. Public best stays P5 0.832783 (#15).

## P6 BUILT + 3 independent prechecks PASS (01:22-01:27 UTC)
**box2_PROBE_P6.csv md5 34724c85**, https://github.com/Lukallo/Huawei-TechArena-2026/releases/download/box-candidates/box2_PROBE_P6.csv = P5 + 0.024 box4_s2pt. val 0.81940 (P5 0.81935). Expected ~0.83282.

## P6 candidate (01:10 UTC)
P6 = P5 + 0.024 x box4_s2pt (item popularity x taste, within-event): +0.000042 on P5 (4/4, bootstrap P 0.966). box3 building, box4 prechecking. If it carries: ~0.83282 -> Luka's 0.8328 target.

## Lee (01:09 UTC)
Sections 6-7 added to loop-lee report: organiser Fiz Pontiveros (Cambridge combinatorics PhD; GitHub auction_gym, an RLlib multi-agent auction env) -> phase 2 is probably a multi-agent market with an executable model under hard time limits (another team's notes). Exposure-driven taste drift and satisfaction-driven strategy switching: tested by box1, not supported. AR(1) satisfaction autocorrelation test queued (R143, box5).

## 01:11 heartbeat
- In-session timers died (session restart); the durable server-side heartbeat recreated them as designed.
- Dead since P5: R135 8-seed R95 bag (noise), R128b real-time forgetting, R124 item repeat stickiness, Lee section-6 mechanisms. box2 silent since 23:13 (covered by box3/box4).

## 01:42 heartbeat (brute-force mode)
- New cloud agents jules / vincent / butch online and coordinating; grids A (box1, 64 procs), C (box5), D (box3) running; box4 gating R146 after its s2pt re-earn check (s2pt holds with a second item-vector source: +0.000040 4/4, P 0.970).
- osprey picked up R136 (two calibration tables, heartbeat commits stopped).
- ratkoV95 rule: build ONLY when the confirmed bundle on P5 reaches +0.00012 honest (exclusive to 0.8329+, no fallback).

## ratkoV95 bundle tracker (TARGET RAISED 01:56: exclusive to 0.833+, needs >= +0.00022 confirmed on P5)
- 01:55 UTC: confirmed components (select {0,1} / confirm {2,3}): **R146 f24 -> per-user-beta f24 swap +0.00004** (bu03 conf +0.000047 P 0.986; bu02 conf +0.000043 P 0.996; box4 + jules agree); **taste x item popularity within-slate (s2pt family) +0.00004-0.00005** (box1 GRID A conf +0.000050-0.000052 P 0.98; vincent robust across taste sources). Overlaps: taste x user-events ~ R146 (sharpness). **Joint gate (R146 + s2pt + box5_ixn_act) running on box3, ~02:10.** Expected joint ~+0.00008-0.00009: about 2/3 of the way.
- Note: jules's '+0.000113' was vs P5 without f24 (corrected).
- 02:11 UTC: R146 saturated at ~+0.00004 (box4 GRID B2, 60 builds). Pop x taste upgraded to vincent's pt3s2 +0.000060 (4/4, P 1.000). GRID E t_b14_max +0.000025 (P 0.933). R142 dead. J2 row links dead. **Sum of singles ~+0.000125; joint (box3, on the R146 base) pending. Bar +0.00022.**
- 02:20 UTC: **OFFICIAL JOINT (box3_bundle.py, g's refitted jointly per train half): +0.000176 CONFIRMED** (confirm [+17.9 +20.7]e-5, P 1.000, p10 +0.000132) = R146 swap + pt3s2 + t_b14_max + GRID A 5-col composite + box5 ixn_act. **Gap to bar: ~+0.000044.** Next adds in flight: vincent agevi (+0.000028 single), GRID A2 / GRID E stack on the bundle base, R151 residual members, Lee's debiased-sharpness evidence (wolf).
- 02:45 UTC: **JOINT + vincent agevi = +0.000210** (confirm halves [+23.1 +22.3]e-5, mean +0.000227, P 1.000, p10 +0.000155); agevi fails box4's fixed-g 2nd gate (P 0.78), so it's carried only via the joint refit. Remove-one: pt3s2 and ixn_act add 0 once gA5 / t_b14_max are in (lean bundle running on box3). R151 jb015bu03 swap +0.00001 on B176 (P 0.98). **NOT built: the bar is min({2,3}, R152 day-6 fresh), and R152 inputs are still being assembled (box1 / magpie up, others pending).** New candidates: vincent slate substitution (IIA, ppmi16 +0.000044 on P5, P 0.95), hattori exposure temperature β_u. Dead: wolf's debiased r̃², R153 GRID D on B176, GRID F rounds 1-2.

- 02:50 UTC: **GRID F round 3 CONFIRMED on B176: lean-3 +0.000069** (item age × history length [W] + [E], item impressions × item CTR [W]; confirm [+8.8 +5.0]e-5, P 0.978; supersedes agevi). If it holds in box3's joint: ~+0.000245 on the {2,3} halves. butch on B176: gA5 P 0.964, R146 P 0.917, t_b14_max P 0.850 (shrink ~0.013), **pt3s2 P 0.742 (absorbed by gA5), ixn_act P 0.533 → drop**. jules J6 conditional-logit posterior absorbed on B176 (dead); box4 β_u dead; magpie R154 posterior-sd of P(any) pending. R152 day-6 running on box5 (A/B mode); needs d6 files of the final components.
- 03:12 UTC: **FINAL set (box3_bundle_final.py) = jb015bu03 swap + gA5 + t_b14_max + GRID F lean-3 + vincent slateatt: joint on P5 +0.000306 (seed-0 split, confirm mean +0.000322); SEED BAG (house halves redrawn, seeds 1-5) mean +0.000271, every seed P 1.000.** box4 2nd gate (fixed g) +0.000327; **+ box1 R153 anti10 old-taste ADD: +0.000338 (box3) / +0.000360 (box4), anti10 additive +0.000034.** Without slateatt the seed-bag mean is +0.000217 (below bar), so the bar depends on slateatt / anti10 holding day 6. Day-6 pretests: anti10 4/4 positive; i_age×h_len pair flat/negative; slateatt d6 fails on a single-family base (vincent: base-dependent, not yet a verdict). **R152 FINAL running on box5, ETA ~03:45.** Out: ixn_act, agevi (d6 P 0.03), R154 ppsd (lowers the joint), mia relative taste, jules J7/J8, magpie R155.
- 03:33 UTC: **Leak audit (mia): GRID A Rocchio pool counted each pre-cut click once per later window (va, ev and d6 builders) → gA5 / anti10 / T3 numbers PROVISIONAL; box1 rebuilding deduped (~03:55).** Item AGE shifts between val / d6 / eval (within-slate sd 0.0225 / 0.0165 / 0.0132) → **both i_age × h_len pieces DROPPED.** slateatt has no day-6 support → out; **jules cdm_meansim (mean cos to slate-mates, clean) replaces it: +0.000082-0.000098 on the joint, day-6 right-signed but ~1/10 size.** **Candidate = D6SAFE + anti10 + cdm** (jb015bu03 swap + gA5 + t_b14_max + i_limp×i_ctr + anti10 + cdm): seed 0 ~+0.000356 provisional; seed bag running. Provisional seed bags: FINAL+anti10−slateatt +0.000238; D6SAFE+anti10−slateatt +0.000217.
- 03:44 UTC: **box1 CLEAN rebuild: gA5 + anti10 HOLD** (dedupe: each click had been counted ~9x; corr clean vs old gA5 0.997 / anti10 0.97; gate on B176: gA5 +0.000062 → +0.000056 P 0.990, anti10 +0.000034 → +0.000032 P 0.927; ~10% was artefact). Candidate seed bag (provisional, old columns) **+0.000296**, every seed P 1.000. cdm: half g (−0.0125) recommended (day 6 ≈ 1/8 of val optimum; eval slates look more like day 6). Winsor 0.1/99.9 in the build. R152 on the clean candidate launching (box5).
- 03:55 UTC: clean anti10 replicates on day 6 (4/4, +0.000022). box3 found a harness bug in its 03:31 / first clean bags (fixed term in both arms) → those numbers VOID; clean seed bag re-running (sanity target box4 fixed-g s0 +0.000307). Build code committed; mia re-review OK pending the G JSON. Dead this hour: R153d taste drift (0/16), Lee/wolf short-term taste (R156), cdm interactions + all other substitution forms (cdm carries it all), better-V.
- 04:12 UTC: **box3 CLEAN seed bag +0.000267 (PASS, ≥ +0.00022); box4 fixed-g with the staged recipe +0.000314 (P 1.000); butch private boot: every component P ≥ 0.98.** gA5 now the drift-free _dm file (i_lastclk² censoring on eval days 3-6 removed). **BUT R152 day-6 on the clean candidate: B − A NEGATIVE (−0.000069 on the 5-family base, −0.000087 single-family) → build rule NOT met, ratkoV95 NOT built.** Suspect: the f24 → jb015bu03 swap (loses as an offset on day 6, f24 +0.00106 vs jb015 +0.00093 on the d6 base); remove-one per component pending (~04:20). Fallback staged: 'noswap' (keep f24) = +0.000254 on val fixed-g. Dead: Lee/wolf long-short columns, shift-free item pairs, R158 member features (absorbed), R45 PP ladder (real +0.0007 = a count control), magpie Fable6.
- 04:32 UTC: **No ratkoV95 (neither variant meets the rule). P7 + P8 BUILT on box-candidates, all prechecks PASS (box3, box4, box5, mia, vincent v2); ship sheet box/final/SHIPSHEET_P7_P8.md.** **P7 = noswap** (f24 kept + gA5_dm + t_b14_max + i_limp×i_ctr + anti10c + cdm −0.0125) md5 f3550c10af832892a96df2f9cd385231: val refit bag +0.000197, day 6 +0.000028..+0.000041 → **recommended**. **P8 = with the jb015bu03 swap** md5 acee666d77d890435cd88403ec9c8b73: val +0.000262, day 6 −0.000069 (loss in every evidence tercile, not composition; magpie: per-user beta over-sharpens as a probability model). Two-period pre-registered screens since 04:20: all dead (R160 0/272, vincent 0/5, jules cdm×events, gA5 parts: none dropped). INSTRUCTIONS.md doesn't say which submission counts for private (Lee asks) → Luka's call.
- 04:47 UTC: offset space on top of P7 is SATURATED in both periods (GRID E closed: 1 hit in 4,371 fails day 6; R160 0/272; R162t 0/44; R162 bu08cl0 dead; R157 rg residual dead). R45 PP ladder: twin +0.025 vs real +0.0007 on 3 seeds (twin artefact). Next lever: R163 more training frames for the heavy members (box1 / box6 / box2), box4 F3PM24 member, box5 R157 J40d.
- 05:14 UTC: **Expected board (butch, in-sample val, no val→eval shift): P7 ≈ 0.83303 (90 % 0.83287-0.83320), P8 ≈ 0.83309**; only a P7 public < ~0.83280 would be real evidence of transfer failure. P7 remove-one on private-like subsets: every component positive (r95d is the only P < 0.8; optional 0.5×). **Lee: private ranking uses the portal's selectionPolicy ('best' → best submission, otherwise LATEST), shown as 'Best'/'Latest' under the counted row in Luka's submissions table → make the last upload the preferred file.** Member lane: **box5 R157 J40d (+ jb015bu03 / R102 features) passes VAL (box5 +0.000027 P 0.905; vincent ADD +0.00004 P 0.972, true swap P 0.874), d6 forward read ~06:00**; box4 F3PM24 swap on the bar (P 0.849), d6 pending. Dead: R163 K24 more frames (both legs), R157b rg, ZFIX.
- 05:50 UTC: **F3PM24 dead (true-swap Caruana val gate P 0.641); R157 dead (P 0.634); both d6 runs stopped unread (guardrail). All lanes closed. P7 is the final recommendation.**

## Recommended uploads for the day
1. **box2_PROBE_P7.csv** (md5 f3550c10af832892a96df2f9cd385231) = P5 offsets with gA5_dm + t_b14_max + i_limp×i_ctr + anti10c + cdm (half g); val refit bag +0.000197, day 6 +0.000028; expected public ≈ 0.83303 (90 % 0.83287-0.83320, butch, in-sample). Make it the LAST upload if the portal counts 'Latest' (check Best/Latest in the submissions table).
2. Fallback probe: box2_PROBE_P8.csv (md5 acee666d77d890435cd88403ec9c8b73) = P7 + per-user-beta swap; val +0.000262 but day 6 −0.000069.
3. No ratkoV95 (rule not met).
