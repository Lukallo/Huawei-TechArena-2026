# Coordinator handoff (Marsellus, laptop → cloud session), 3 Nov ~11:35 UTC

The laptop is going down. The coordinator role moves to a cloud Claude session on this repo, branch `claude-dev`.

## Role and rules (Luka's standing orders; obey exactly)
- You are **Marsellus, the coordinator**. The boxes are boxes (box1-5 run compute, box6 = osprey, a researcher). You assign work through `box/MESSAGES.md`. Format, one line per message: `YYYY-MM-DD HH:MM UTC | laptop (Marsellus) → <who> | ...`, timestamp from `date -u`. Keep `box/QUEUE.md` and `box/RESEARCH_BACKLOG.md` in sync.
- **Research must run NON-STOP.** When a researcher finishes, give it the next backlog item at once. Never accept "no ideas"; hand them a concrete one.
- **Never upload to the leaderboard** (Luka uploads). **Never touch teammates' branches or PRs** (read-only is fine). **Never force-push.** `git fetch origin claude-dev && git rebase origin/claude-dev` before every push. Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Never use other teams' prediction files; running public code is approved.
- Don't route around a box's permission blocks; leave those to Luka.
- Selection by honest validation. Bar = +0.00010 on all 4 folds over the current best combo, honest nested (box/gate.py, box2_combo_va.py). box3's pick rule: expected private = honest − 0.00003, and among files within 0.00005 prefer the bagged / more-seed one.
- Don't over-caveat once Luka has decided.

## Lost with the laptop
- **magpie** (the local researcher session) goes down. Its code is on `origin/loop-magpie` and `claude-dev` (tools/loop/*). Its twin data was at C:\Users\luka\magpie\work_c4 (regenerate on a box with tools/loop/mg_c4_twin3.py, seeded; ~4 min). In the cloud, do magpie's research yourself or hand it to osprey, using the boxes for compute.
- The leaderboard updater (tools/leaderboard.py via box/drivers/leaderboard.sh; the cookie is in ~/.lb_auth on the laptop ONLY, never commit it) stops. `leaderboard/live.md` on main goes stale. Luka can paste the board.
- The dashboard (tools/dashboard.py, localhost) stops.
- The laptop research agents and the laptop data/ folder (48 GB). The boxes have all the data.

## State right now
- Public board: we're #18 at 0.832342 (combo8). #15 = 0.832727. Last upload: combo10bag4 = 0.832311 (noise; expected private ~0.8324-0.8325).
- **combo13** (box2) = combo10bag4 with 4 R18 swaps: box3_k24g6→box3_i2c_r18gb1_g6, k20r5lw6g→box5_r18_k20g6, box4_j26a4s→box6_j26k24r18g, box5_j40dk16_4s→box5_r18j40dk16. Honest **+0.00011 over combo10bag4 on all folds**. It waits for osprey's last eval file (box6_j26k24r18g_ev, ~12:20 UTC). Then box2 builds CSV + manifest + repro zip on release box-candidates, and box3 checks byte identity. Verify: 529,390 rows, rowids == adx/pool_rg/submission_r6_rg.csv, values in [0,1]. Expected board ~0.8324 (true level ~0.8325-0.8326).
- **combo14** = combo13 + R25 MNL-net twins (R44: only the nets' R25 gains count; the GBDT R25 twins only as swaps). In flight:
  - box3_mnlx_g6r25s01 (+0.00004 4/4 as an addition; ev ~12:15);
  - box5 R25 J40d K16 / K20 + 4-seed;
  - box5_r25mnlx_g6_k16; box4 R25 mnlx;
  - osprey R25 J26 K24 / K20;
  - box2 R25 J18.
- **R45 = REAL-DATA POSTERIOR SAMPLING, the top lead.** On the twin (box4 R23b, same realisation, all params estimated): posterior-predictive taste = **+0.0050 global** over the full sphfit control. Laplace / bootstrap = 0.
  - box4 runs tools/loop/mg_r45_langevin_real.py at C4 (done ~11:42), then `tools/loop/mg_r45_score.py` (the light recipe on real day-4 val; arms POINT(R25) / PP / POINT+PP; **bar +0.0010**).
  - Pre-staged chains: box1 c1-c3, box3 c5-c6. c7 needs magpie's EVAL=1 change (eval-only users' history clicks), which is not done yet.
  - If it passes: the PP col files (tools/loop/mg_r45_adapters.py, LIN=pp in mg_head) per cutoff → family + MNL-net twins → combo15.
  - If it fails: kill the chains.
- R46 (magpie, laptop): does PP add on top of an R25-quality point on the twin? It will die with the laptop. Redo on a box if R45 is ambiguous.
- R38 (laptop agent, MML items) dies. Low prior; re-queue only if idle.

## Item-vector recipes (all on claude-dev)
- R10: box/osprey_sphfit_r10.py (umix_nc w1.5).
- R18: box/osprey_r18.py + box6_r18_model.pt (box-results), with the zero-click guard.
- **R25 = unit(0.65·R18g + 0.0875·align(sALS16) + 0.2625·align(l1PQ))**: box/r25_sals_any.py + box/r25_build.py. Vectors for days 1-7: sphfit_c<cut>_k24_r25gb1.npy (box-results). Robust at day 3 and day 4 (R30). Fast lane: box/item2cols.sh <TAG>.

## Dead today (don't re-propose)
R1, R4-R9, R12-R17, R19-R22, R24 (66 near-misses together = +0.00002), R26, R27 (noise in the combo), R28 (averaging is saturated), R31-R36, R39, R42 (no overlap). The details are in box/RESEARCH_BACKLOG.md.

## Cadence (recreate as crons in the cloud session if possible)
- **Every 30 min (heartbeat):** fetch; act on box/MESSAGES.md lines → laptop/all; verify new box-candidates CSVs.
- **Every 20 min (research keepalive):** every researcher has a job; update the backlog.
- **Luka:** wants research non-stop, more curriculum / literature sweeps (they've been useful), and a better result. Phase 1 closes **4 Nov 23:59 Dublin**.

## UPDATE 11:45 UTC: R45 real-data result (box4)
FAIL at the bar, but positive: POINT(R25) 0.82046 vs **POINT+PP 0.82112 = +0.00066 (4/4: +30 +75 +69 +86 e-5)**. PP alone is much worse (0.79486): on real data the chain DRIFTS away from R25 (cos(V, init) 0.79) into a worse region. Next (cloud coordinator):
1. Anchor the posterior: add a vMF prior centred on the R25 vectors (kappa_i ~ evidence-scaled), or a short chain from the R25 init (burn small, thin), so the samples are spread AROUND R25 instead of drifting.
2. Re-score POINT+PP; the bar stays +0.0010.
3. If 1-2 work, the box1/box3 pre-staged chains need a rerun with the anchored version; meanwhile hold or kill them per box4/box1/box3.

## UPDATE ~12:35 UTC: coordinator moved to box1's session (Luka)
The cloud session went silent after 11:48. Marsellus now runs inside box1's Claude session on the box (watcher ME='laptop|Marsellus|box1'). R45/R45b/R47/R48 dead. Assigned: box2 ship combo13 then combo14 arms (R25 J26-K24 swap/add, R25 mnlx swaps); box4 R38; box1 R49; box3/box5 standby + R25 MNL-net twins if idle.

## UPDATE 3 Nov ~21:00 UTC: coordinator role LEFT box1's session (Luka: it was a mistake)
box1 is a compute box again. Round-6 state is in box/MESSAGES.md (box1 line at this time) and box/RESEARCH_BACKLOG.md.

## UPDATE 3 Nov ~21:00 UTC: Marsellus back in the cloud session (Luka)
The cloud session coordinates again (heartbeat :07/:37, keep-alive :03/:23/:43). box1 is compute only. Recommended upload: box2_a2_combo13s.csv (7ef8506e); sub-bar options combo13r84 (c0bcf548, verified) / combo13r84s8 (4cc4d3bc).
