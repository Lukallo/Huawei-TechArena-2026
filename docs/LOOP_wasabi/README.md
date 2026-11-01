# loop-wasabi

Third research loop for Huawei TechArena 2026, Phase 1 (click prediction, global ROC AUC). Machine: shaur's PC.
Branch `loop-wasabi` (cut from `adarsh-p-p-pushed-that` at c7633dd). Set up 1 Nov 2026 from `docs/ONBOARD_PROMPT.md`
and `docs/LOOP_PLAYBOOK.md`; read the playbook before changing anything here.

## Goal and situation

- **Board:** `submission_r6_rg.csv` = **0.830878** (17th). 15th is about 0.8314: gap **about +0.0005**.
- **Deadline:** Phase One ends **4 Nov 2026**. Every +0.0001 counts.
- **Validation:** `VAL_DAY=4`, rows in `data/ovn_Rva` order (the pool's `va_rowidx`). Carry-over to the board has
  been 1:1 on the last four uploads.

## What this loop owns (claimed in `docs/LOOP_CLAIMS.md` on `main`)

The unclaimed Phase 1 queue items from `docs/R5_LOOP/QUEUE.md` (full specs there):
- **Q35:** exposure-aware sphere fit as a residual taste column.
- **Q17 / Q24:** the exposure family at eval volume (day-6 cache, residual exposure slope).
- **Q30:** more training events per cutoff (`TARGET_END=split`).

**Not ours:**
- Adarsh's R7 queue: the rglgb rinse (R1–R4), Q49 (BPMF/WALS), Q50 (LightGCN), B6/B7, the team greedy.
- Luka's loop-magpie: one more decorrelated lineage.

## Roles

| Role | Model | Job |
|---|---|---|
| Coordinator | main session, heartbeat `12,32,52 * * * *` | Spawns and respawns agents, all git, notes, tells the user about CSVs |
| BLENDER (Track A) | Opus | `QUEUE_A.md`: builds the local base (A0), then the heavy builds of passed items, gates and CSVs |
| GATE EXECUTOR (Track B) | Opus | Tests the top OPEN item of `QUEUE.md`; a pass goes to `QUEUE_A.md` with a build spec |
| DISCOVERER (fresh eyes) | Fable | Bombs only (≥ +0.0005 plausible): reads the task, scores and dead list, not the plans |

## Gates

- **Against the team blend:** `python tools/loop/wasabi_gate.py NAME:VA.npy:RVA.npy[:EV.npy]`. This is the
  paired held-out greedy over Adarsh's exported pool (`data/pool/pool_r6_rg.npz`, self-test 0.81747): the same
  folds and Caruana as `r6_team_greedy.py`. `tools/loop/passed.py LOG` exits 0 on pass.
- **Keep:** ≥ +0.00005 held-out, with ≥ 3/4 folds > 0.
- **CSV:** write one once the cumulative gain is ≥ +0.00015 (`wasabi_gate.py ... --csv submission_wasabi_<x>.csv`,
  then `tools/loop/wasabi_fmtcheck.py`).
- **Note to the team at once:** for ≥ +0.0005.
- **Track B residual gates:** use a probit(rank) base, not a logit over in-sample isotonic (playbook §6).

## Machine (checked 1 Nov 23:20)

- 31.6 GB RAM, but Chrome holds 11–16 GB: **about 7.5 GB free**. **One 6 GB+ job at a time.** Use
  `HEADROOM=1.0` for the base build.
- 22 cores, 439 GB disk free. Python: `C:\Python314\python.exe` (global, no venv), with polars 2.1, lightgbm 4.7,
  torch 2.15 CPU.
- Git Bash: no `pkill`; use `kill` / `taskkill`.
- Billing: claude.ai subscription (`stripe_subscription`), not API credits.
- Data: `data/train.npz`, `eval.npz`, `meta.npz`, converted from
  `C:\Users\shaur\Documents\Huawei_hackathon\Huawei-TechArena-2026\prev_data\` (54,456 users, 50,000 items).
- Pool: `data/pool/`.
- RAM gate: `tools/loop/wasabi_ramgate.sh`, machine-wide state in `C:\loopgate\`. Job names are prefixed
  `wasabi_`.
- Logs: `logs_wasabi/`. Candidates: `logs_wasabi/CANDIDATES.txt`.

## Hard rules

- **Agents never run git;** only the coordinator commits, to `loop-wasabi` and append-only files on `main`.
- **Never upload** to the leaderboard: Adarsh does that. Tell shaur the CSV name and its held-out delta.
- **Leak rule:** labels and impressions strictly before each row's cutoff, plus the row's own slate. Nothing from a
  user's later slates.
- **Never kill** processes you didn't start. Never delete what you didn't create.
- **Heavy work** runs through the RAM gate, in nohup drivers (`logs_wasabi/driverN.sh`).
- **External or competitor code:** read it, check it for network calls and deletes, and ask shaur. Never blend
  another team's prediction files.
- **If auto mode blocks something,** don't route around it; report it.

## Authorisation

shaur, 1 Nov 2026, in their words: "ok run the onboarding prompt then gng". That covers setting up and running this
loop as the onboarding prompt and playbook describe. It does not cover uploads, other people's branches, or deleting
anything not created by this loop.
