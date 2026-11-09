# loop-feinmaster: between-event ranking and the weak cohorts

**Owner:** Nihal (coordinator: Nihal's Claude Code cloud session). Branch `loop-feinmaster` (cut from
`adarsh-p-p-pushed-that` at c7633dd, 1 Nov 22:40). Repo `/home/reddy/Huawei-TechArena-2026`, data in its
`data/` (built here by `convert.py` from Nihal's Drive copy). Exported team pool: `/home/reddy/fm_pool/pool_r6_rg.npz`
(from `agent-exchange/2026-11-01_adarsh-to-luka_r6_rg_pool.zip` on main).

**Machine (since 2 Nov 13:20): local WSL2 Ubuntu, 27 GB RAM, LOOP_CAP about 19 GB, 12 cores; repo `/home/reddy/Huawei-TechArena-2026`, pool `/home/reddy/fm_pool`, gate state `/home/reddy/loopgate`, venv `~/fmenv`.** Before that: Linux cloud container, **15 GB RAM, no swap**, 4 cores, about 30 GB writable disk, Python 3.13 (numpy,
scipy, polars, lightgbm, scikit-learn; torch not installed). Ephemeral: the container is reclaimed after inactivity,
so data, caches and logs vanish with it. Everything worth keeping (scripts, docs, small score arrays named in notes)
is committed by the coordinator; big arrays are rebuilt by drivers.

**Where we are (1 Nov 2026, 22:40):** team board best `submission_r6_rg.csv` = **0.830878** (17th). 15th is 0.831467:
gap **+0.0006**. Phase One ends **4 Nov**; final ranking = PRIVATE AUC. Validation carries to the board about 1:1
(held-out team greedy, 4 event folds, board SE about ±0.00012).

**What this loop owns (Nihal, 1 Nov: "Between-event / weak cohorts"):** the global-AUC side of the problem, and the
cohorts where we are weakest, as gated families or residuals over the r6_rg pool:
- between-event ordering (P(any click) per event, how event-level scores combine with within-slate shares);
- **new users** (u_imp = 0, 2,860 val events, team 0.7469), **empty history** (552 events, 0.5628), **history 1–4**
  (5,894 events, 0.7449), and long-delay events (≥ 48 h, 3,973 events);
- cohort specialists whose scores join the pool as a family (rows in `ovn_Rva` order through `va_rowidx`).

**Not ours** (see `docs/LOOP_CLAIMS.md` on main): loop-wasabi (Q35, Q17/Q24, Q30); Adarsh's R7 (rglgb rinse R1–R4, Q49 BPMF/WALS sibling, Q50 LightGCN,
B6/B7, the team greedy for the final file); loop-magpie (a new decorrelated full lineage, standalone ≥ 0.805).

**Already dead in our area (do not rebuild; numbers in `docs/R5_LOOP/RESULTS.md`):**
- Q41 cross-event recalibration of the blend: isotonic P(any) −0.00040, event-level LightGBM P(any) −0.00079,
  a·log S + T·log share −0.00022, row-level calibrator −0.00208. "The rank blend's cross-event order is at a local optimum."
- Q43 delay handling (has-click flat in delay; P(any) scaling best +0.00003); Q40 delay × exposure ≤ +0.00001;
  Q39 per-user no-click drift ±0.00001; Q18 share-only recombination (P(any) already as good as control).
- Q10 eval-matched cohort weights for the greedy +0.00003; Q48 per-segment blend weight −0.00006 to +0.00001,
  logistic stack −0.00024; A6/Q17 eval-volume weighted greedy dropped.
- Round 14: warm-up click density has-click +0.00002; raw exposure coords e_u net +0.00004; rank_xendcg −0.00093;
  first-event-only training −0.00029; self-training +0.00012 (not a candidate).
- Round 12: has-click stake is large (oracle +0.065, share-only −0.0151) but "not learnable from what we have".
- Slates as taste evidence (`docs/SLATE_EVIDENCE.md`); Q5 repeat specialist; Q26 heavy-user structure.
So the prior for this area is low. The discoverer must find a *new* information source or estimator, not a re-fit.

**Resume 1 Nov 23:05 (fresh container):** drive.google.com is blocked by the container proxy, so the data came from
the team release instead: `gh api -H "Accept: application/octet-stream" repos/Lukallo/Huawei-TechArena-2026/releases/assets/699708987`
(`techarena_data_npz.zip`, sha256 39e42878…5d7f, matches the release digest; `gh release download` fails on GraphQL),
unzipped in the repo root. Since 1 Nov 23:15 the same zip is also committed in `data_parts/` (2 parts):
`bash data_parts/rejoin.sh` rebuilds `data/` and checks the sha256. Pool from the agent-exchange zip into `/home/reddy/fm_pool/`. `fm_gate.py --selftest` 0.81747.

## Running on a local machine (Linux or WSL2)
Paths are no longer tied to `/home/user`: the repo root is found from each script's location, and the pool and RAM-gate
state live **next to the repo folder** (`../fm_pool/`, `../loopgate/`), as on the cloud box. Overrides: `FM_ROOT`,
`FM_POOL_DIR` (or `POOL` for the gate), `LOOPGATE`.
- Setup: clone, `git checkout loop-feinmaster`, `pip install -r requirements.txt numpy scipy polars lightgbm scikit-learn`,
  `bash data_parts/rejoin.sh`, then unzip `agent-exchange/2026-11-01_adarsh-to-luka_r6_rg_pool.zip` (on main) into
  `../fm_pool/`. Check with `python3 tools/loop/fm_gate.py --selftest` (0.81747).
- **RAM cap:** `LOOP_CAP` defaults to total RAM − 8 GB (13 GB under 20 GB total). On 32 GB that is **23 GB**, leaving about
  8 GB for the OS, a browser and Claude Code with its subagents. Keep "one 6 GB+ job at a time". On **WSL2**, Linux sees
  only half of Windows RAM by default: set `memory=28GB` in `%UserProfile%\.wslconfig` (then `wsl --shutdown`), or the
  cap is computed from 16 GB.
- macOS is not supported by `fm_ramgate.sh` (it reads `/proc/meminfo` and uses GNU `stat`/`df`).
- Only one coordinator at a time: archive the cloud session before starting a local one.

## Roles (coordinator respawns them on the heartbeat, minutes 17, 37, 57; wasabi uses 12/32/52, magpie 7/27/47)
- **DISCOVERER (Fable subagent, fresh eyes, `fm-discoverer`):** ideas in `QUEUE.md` as `## F<n> [OPEN|RUNNING|DONE|DEAD: why]`
  with mechanism, evidence, a cheap prototype test (< 3 GB, < 20 min), gate spec, build spec, leak note.
- **GATE EXECUTOR (Opus, `fm-executor`):** prototypes the top OPEN F item on VAL_DAY=4 and gates it with
  `tools/loop/fm_gate.py`. A pass moves it to `QUEUE_A.md`.
- **BUILDER (Opus, `fm-builder`):** spawned when `QUEUE_A.md` has an OPEN item; builds val + final eval scores,
  gates, writes `submission_feinmaster_*.csv`.

## Fresh-eyes bomb protocol (Nihal, 2 Nov 2026: "If after a few rounds agents are losing hope, introduce a fresh-eyes fable discovery subagent ... at most three iterations, while the subagent assumes it is its only try to find a bomb")
- **Trigger:** two consecutive discoverer rounds end with no OPEN item that clears the gate, or with an "area spent" verdict.
  Round 4 already gave "area spent", so if round 5 does the same, the trigger fires.
- **What it is:** a Fable subagent (`model: fable`), name `fm-bomb-<n>`, n = 1..3, briefed from BRIEFS.md "FRESH-EYES BOMB".
  Per `docs/LOOP_PLAYBOOK.md` §9, it gets **only** the task, the scores, what is built and what is dead. It never gets the
  team's plans, queues or next steps.
- **Iterations:** at most **3**, each a fresh spawn told that this is its only try. Iteration n+1 starts only after
  iteration n's ideas are gated (or killed by its own diagnostics), and it gets iteration n's dead ideas appended to the
  dead list. Stop early when a CANDIDATE BOMB (held-out >= +0.0010 over A1, >= 3/4 folds) is gated.
- Its ideas go to QUEUE.md as `## FB<n>.<k>`. The executor gates them like F items, and a pass goes to the builder.

## Gates
- One split: **VAL_DAY=4**, rows aligned to the team's `ovn_Rva` order via the pool's `va_rowidx` (479,090 rows).
- `python3 tools/loop/fm_gate.py NAME:VA.npy:RVA.npy[:EV.npy]`: paired held-out greedy, r6_rg pool vs pool +
  candidate, same folds/seed/48-step Caruana as `r6_team_greedy.py` (copy of magpie's `mg_gate.py`). Prints standalone
  AUC, within-event Spearman vs the blend and vs rglgb, and `cand vs base +0.000xx folds [...] (k/4 > 0)`.
- Residual gates over a single model or the blend: **probit(rank) offset**, never logit over in-sample isotonic
  (pure noise scores +0.00038 there).
- **Keep:** held-out ≥ +0.00005 with ≥ 3/4 folds (`tools/loop/passed.py`). **CSV:** cumulative ≥ +0.00015.
  **Team note at once:** ≥ +0.0005. **CANDIDATE BOMB:** ≥ +0.0010.
- Report cohort breakdowns (new user / empty / h 1–4 / delay ≥ 48 h) for every gated item.

## RAM and jobs
- Every job over 1 GB goes through `tools/loop/fm_ramgate.sh` (`run`/`run_bg NAME LOG PEAK_GB cmd...`), state in
  `/home/reddy/loopgate`, loop cap **13 GB** on the cloud box, about **19 GB** locally, headroom 1.5 GB. No swap: an overshoot is an OOM kill. Measure peaks with
  `/usr/bin/time -v` on first run and write them in the queue. One 6 GB+ job at a time.
- Heavy work runs in nohup drivers `logs_feinmaster/driverN.sh > logs_feinmaster/driverN.out 2>&1 &`. Never edit a
  running driver. Done markers `logs_feinmaster/done/`. Caches prefixed `fm_`. Disk guard: `DISK_MIN=4` GB in the gate.

## Hard rules (Nihal, 1 Nov 2026, onboarding instructions)
- Agents never run git and never write to `agent-exchange/` or `docs/LOOP_CLAIMS.md`; only the coordinator does,
  and only to `loop-feinmaster` and append-only files on main.
- Never upload to the leaderboard (Nihal does). Never submit or blend another team's prediction files.
- Before running any external or competitor code: read it, check for network calls and deletes, and **ask Nihal**.
- **Leak-free:** labels and impressions strictly before each row's cutoff, plus the row's own slate. No eval labels.
  State the leak argument in every RESULTS entry. Flag leak risks in anyone's work plainly.
- Never delete anything you didn't create; never kill processes you didn't start. RAM or disk tight → ask Nihal.
- If auto mode blocks something, don't route around it; report what was wanted and why.
- Numbers, not adjectives: held-out delta, folds, file names.
