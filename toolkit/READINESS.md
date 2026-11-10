# Saturday readiness checklist (Huawei TechArena Phase 2, Dublin, 14–15 Nov)

One list for every base we know about. Sources: a pre-mortem by an independent agent (9 Nov) that read SCENARIOS, CHEATSHEET,
STATE, ROLES, PRESENTATION, REHEARSAL and the FAQ; zero's GPU runs; the red-team review; Luka's questions (user threshold,
race conditions). **Owner** = who makes it happen. **Due** = the latest date. zero tracks status in ops #4 and updates this file.
Status: ☐ open · ◐ in progress · ☑ done. Ticked 10 Nov with a source each (commit on main, PR, file or ops #4 post); open items say what is missing.

## A. Rules: could get us disqualified (ask the organisers in writing BEFORE relying on them)
| # | Item | Owner | Due | Status |
|---|---|---|---|---|
| A1 | **May competition data or responses leave the VM** (to the laptop, to a laptop AI chat, to other machines)? Until answered: only numbers Luka types leave the VM; no event data goes to any agent or box | Luka (email, draft in ops `drafts/`) | Tue 10 Nov | ☐ Missing: Luka's email to the organisers and their written answer. |
| A2 | **May any off-VM machine compute** for us during the event (overnight analysis, the fleet)? Until answered: no | Luka (same email) | Tue | ☐ Missing: same email, no answer yet. |
| A3 | **May registered teammates who are not on site help remotely**, and how? | Luka (same email) | Tue | ☐ Missing: same email, no answer yet. |
| A4 | **Are Phase 1 data, offline-chosen hyperparameters and our pre-written code allowed?** (No pre-trained weights in any case) | Luka (same email) | Tue | ☐ Missing: same email, no answer yet. |
| A5 | **The laptop AI can never touch the VM.** The agent settings deny ssh/scp/rsync/sftp. The VM key is a new ed25519 with a passphrase, loaded only in a separate terminal where no agent runs | prep-agents (settings) + Luka (key) | Thu | ☐ Missing: no agent ssh/scp deny settings are committed in this repo, and the new VM key is Luka's step. |
| A6 | **No token ever on the VM.** Code goes over as a `git archive` tarball by scp + md5 check (supersedes "git clone on the VM") | prep-agents (`venue/make_tarball.sh`) | Wed | ☑ `venue/make_tarball.sh` (git archive + `tk/MANIFEST.md5`, 116c11d1, PR #39). `venue-v1` = 8203787f; build-independent fingerprint `grep -v '  VERSION$' tk/MANIFEST.md5 \| md5sum` = 3a92d430… from three builds (winston, ops #4, 10 Nov 09:02 UTC; zero 09:03). Note: zero's linear sheet now puts a read-only deploy-key `git clone` first, with the tarball as plan B (ops #4, 10 Nov 10:30 UTC). |
| A7 | **The repo bundle holds no model or data files** (.pt/.cbm/.npz/.parquet/.csv). Audit script in `venue/check.sh` | prep-agents | Wed | ☑ Tarball excludes `phase2/data/` (e0731e97); `test_e2e.sh` step `bundle_verify` refuses any .parquet/.csv/.pkl or `.git` in the unpacked bundle; `venue/check.py` audit refuses data, model-extension and pickle files outside the bundle rules (116c11d1). winston: "no `phase2/data/` in the tarball" (ops #4, 9 Nov 22:20 UTC). |
| A8 | Never discuss methods with other teams. Never look at their screens or files | Luka | on site | ☐ On site. |
| A9 | Credentials only on paper or in a password manager. Never paste them into an AI chat or the team chat | Luka | on site | ☐ On site. |

## B. Access and setup (the 20-min slot, 11:10–11:30)
| # | Item | Owner | Due | Status |
|---|---|---|---|---|
| B1 | `venue/bootstrap.sh` + `profile.sh` + `run.sh r0` green from a fresh tarball on a fresh Ubuntu 24.04 + CUDA 13 machine | marsellus (`marsellus/venue`), winston review | Wed | ◐ Done: fresh-tarball runs on Ubuntu 24.04 (CPU, no GPU) green, winston (ops #4, 9 Nov 21:18 and 22:20 UTC); zero ran bootstrap → profile → r0 → mask with CHECK PASS from a clean home on `venue-v1` (ops #4, 10 Nov 10:30 UTC; bootstrap 152 s). Missing: no post names a CUDA 13 GPU image for a full bootstrap + r0 run; that is the Thursday drill (B2). |
| B2 | **Thursday drill: Luka types bootstrap plus one full round** on a fresh Vast H100 image, with a stopwatch. Target <10 min to a valid R0 | zero (rents) + Luka | Thu | ☐ Missing: the drill itself (Thursday). |
| B3 | Slim wheelhouse (only what's missing; never reinstall the provided torch), tested against a preinstalled torch. Copies on **the laptop and a USB stick** | marsellus + muthur | Thu | ◐ Done: draft release `venue-wheels-v1`, 28 wheels + MD5SUMS (muthur, ops #4, 9 Nov 17:11 UTC); core set `venue-wheels-core-v1.tgz` 186 MB, md5 024cabf3…, tested in a fresh py3.12 venv (muthur, ops #4, 10 Nov 11:05 UTC). Missing: the test on top of a preinstalled torch (Thursday drill) and the copies on the laptop and USB stick. |
| B4 | Port 22 blocked or a captive portal: ask the organisers for the port, bastion or web console. Phone hotspot with data. `ServerAliveInterval=30` in `~/.ssh/config` | Luka | Fri | ☐ Missing: the question to the organisers, hotspot data and `~/.ssh/config` (Luka). |
| B5 | First-login checks: `nvidia-smi`, `which tmux` (nohup fallback), `df -h`, `python -V`, internet test (`pip download`), clock | `venue/profile.sh --vm` | Wed | ☑ `venue/profile.sh --vm` checks GPU, tmux, disk, RAM, cores, python, torch/CUDA, internet, /tmp noexec, clock (116c11d1, PR #39); step C2 of zero's tested practice sheet (ops #4, 10 Nov 10:30 UTC). |
| B6 | Pastes: move files by scp, never by pasting code. Quoted heredocs only (`<<'EOF'`). Know the US layout for a web console | Luka | on site | ☐ On site. |
| B7 | Laptop clock on Europe/Dublin (UTC in November). Take deadlines from the organisers' clock | Luka | Fri | ☐ Missing: Luka sets the laptop clock (Fri). |

## C. Submissions
| # | Item | Owner | Due | Status |
|---|---|---|---|---|
| C1 | `venue/check.sh` runs the bundle with `env -i`, `CUDA_VISIBLE_DEVICES=` (CPU only), from another directory, with no network (`unshare -n`), timed against the limit, and writes an md5 manifest | marsellus (`venue`), winston tries to break it | Wed | ☑ `venue/check.py` (via `check.sh`): env -i, `CUDA_VISIBLE_DEVICES=`, other cwd, `unshare -n`, SIGKILL at the limit, MANIFEST.md5 (116c11d1, PR #39). winston `race_tests.sh` 6/6 SAFE on ab2b04a9 (ops #4, 9 Nov 22:20 UTC). |
| C2 | Native model formats only (.cbm, xgb .json, torch state_dict). Relative paths. No training data read at inference | marsellus | Wed | ☑ Native export/load: lgb .txt / xgb .json / .cbm, arrays in npz with allow_pickle=False, test_native.py (28216855, PR #39); check.py refuses pickles. Out-of-bundle readers FAIL in winston's T5 (ops #4, 9 Nov 16:45 UTC) and in `test_e2e.sh`. |
| C3 | Bundle naming `r{N}_{githash}_{HHMM}` + one manifest line in `scores.tsv`. Ask: how do we upload, does the last or the best submission count, is there a size limit? | prep-agents (script) + Luka (ask) | Wed / Sat | ◐ Done: `run.sh --round N` names bundles `R{N}_{rung}_{githash}_{HHMM}` and check.sh appends one `scores.tsv` line (116c11d1; e2e step `round_naming_scores`). Missing: Luka's questions on upload method, last-vs-best and size limit (Sat). |
| C4 | A valid baseline is submitted by T+60 every round. Freeze 30 min before each deadline | Luka | on site | ☐ On site. |
| C5 | Race conditions in our scripts: two jobs on one OUT, kill -9 mid-write, a half-done re-run, the limit hitting mid-write, the GPU busy. Each must be safe or refuse clearly | winston | Thu | ☑ winston `race_tests.sh` 6/6 SAFE on #39 @ ab2b04a9 (ops #4, 9 Nov 22:20 UTC); half-built `--detach` bundles hidden, #54 GREEN @ 2715d3a1 (ops #4, 10 Nov 02:43 UTC). Kits in `venue_breaktests/` (PR #45). |
| C6 | Data quirks: string/int IDs, duplicate users, empty histories, unseen or changing item IDs, timezones, extra/missing columns, all handled. Machine quirks: few cores, noexec `/tmp`, no internet/GPU, low RAM, strict output format | winston | Thu | ☑ `venue/agents/datanorm.py`; winston quirks 95/95 and feedback 15/15 on #39 @ ab2b04a9 (ops #4, 9 Nov 22:20 UTC; CLAIMS.md winston DONE line). |

## D. Modelling and strategy
| # | Item | Owner | Due | Status |
|---|---|---|---|---|
| D1 | Scoring hypotheses H1–H7 (+ H8 user threshold, H9 collisions, H10+ simulator mechanics) mapped to first moves | marsellus (SCENARIOS) | Thu | ☑ `toolkit/SCENARIOS.md` H8–H15 with first moves (4a780334). |
| D2 | Sim covers user models U1 soft MNL / U2 hard threshold argmax / U3 threshold + uniform / U4 position bias × bot / clone / adaptive rivals × collision rules. Report the most robust policy | marsellus (`market-v3`) | Thu | ☑ PR #47 (market-v3): U1–U4 × bots/clones × split/first-listed/nobody/fastest; `phase2/market/ROUNDS.md` §C2 reports laneA_mask/learner best against bots in every cell, with the clone + nobody/fastest exceptions; recent-first tested and not adopted (§C2 part 3). |
| D3 | **Round-1 diagnostic script** (<2 min on the laptop, **only if A1 allows; otherwise on the VM**). It reports which user model, the no-pick rate, calibration, collisions, the noise SE, and how well each model predicts the simulator (simulator identification) | marsellus | Thu | ☑ `run.sh diagnose` / `venue/diagnose.py`, advisory only (POLICY always mask), PR #46 merged @ 68a90e65; winston GREEN on a5ea25b3 (CLAIMS.md winston DONE line). |
| D4 | Noise floor: a change smaller than 2 SE between rounds counts as no information. Change at most one policy knob per round | Luka (rule on cheat sheet) | on site | ◐ Rule written: CHEATSHEET.md "below √2 × 2 SE (diagnose §6 prints the number) is noise", one change per round. Missing: applying it on site. |
| D5 | GBDT default CatBoost GPU → XGBoost GPU → LightGBM CPU; SASRec fp32, sized on the real data in round 1 (measured: `gpu_smoke/RESULTS.md`) | marsellus (`scorer-v2`, `sasrec-v2`) | Wed | ☑ `toolkit/gbdt.py` AUTO_ORDER catboost-gpu → xgboost-gpu → lightgbm-cpu (b874f54f, PR #42). SASRec v2 was a negative result, v1 stays default (draft PR #43). CPU build time measured: ~30 s at 1M GBDT rows, 2–4 min at 5M (CHEATSHEET.md, 7066f706; ops #4, 9 Nov 21:04 UTC). Sizing on the real data happens in round 1. |
| D6 | Objective switch (pick / play / replay / weighted), new-item scorer, stateless learner, calibration, value-ordered anytime, seeded tie-break | marsellus lanes | Thu | ◐ Done: objectives + new-item scorer (PR #42, `phase2/offer/offer.py`), stateless learner (PR #47, `run.sh learn`), `run.sh calibrate`, value-ordered anytime (116c11d1, e2e step `anytime_value_ordered`). Missing: no seeded tie-break found in `venue/` code (only in `phase2/market/sim.py`). |
| D7 | Time-box rule: if a rung isn't valid by its deadline, ship the previous rung. No sunk cost | Luka (cheat sheet) | on site | ◐ Rule written: CHEATSHEET.md "a rung not valid by its slot → ship the previous". Missing: applying it on site. |

## E. People, logistics, presentation
| # | Item | Owner | Due | Status |
|---|---|---|---|---|
| E1 | Cheat sheet page 3 + `coord/ROLES.md` rewritten for **one typist + a laptop AI reviewer** (the builder never reviews: the AI gets the diff, the check output and the gate result) | marsellus (text) + Luka & Adarsh (ROLES) | Thu | ◐ Done: cheat sheet p.3 for one typist + AI reviewer, PR #48 (80505c2b); linear rewrite in progress on `marsellus/linear-sheet`. Missing: `coord/ROLES.md` is still the old TBD table (Luka & Adarsh). |
| E2 | Deck 90% done by Sat night and rehearsed once with a timer. PDF on USB. Answers drafted for: what we built before vs on site, how AI was used, the policy rationale, numbers per round | marsellus (deck) + Luka (rehearse) | Fri / Sat | ◐ Done: fact-checked deck, PR #56 (e3785dd6). Missing: the timed rehearsal and the PDF on USB (Luka). |
| E3 | **Luka's code walkthrough on Thursday**: he can explain every module aloud (the jury will ask) | Luka + marsellus | Thu | ☐ Material ready: `toolkit/WALKTHROUGH.md` (PR #48). Missing: the session itself (Thursday). |
| E4 | Kit: laptop + charger, **2 Type G (Irish) adapters**, a small power strip, USB-C → HDMI adapter, USB stick (tarball, wheelhouse, deck PDF, cheat sheet, public SSH key), phone hotspot data, printed cheat sheet (4 pages), ID + invitation | Luka | Fri | ☐ Missing: Luka packs the kit (Fri). |
| E5 | Travel: arrive Friday (by 16:00 if flying), stay walking distance from Clayton Hotel Cardiff Lane, check-in Sat 10:00 | Luka | Fri | ☐ Missing: Luka's travel (Fri). |
| E6 | Stamina: eat at lunch and dinner; the overnight job is launched by 20:30 (if allowed); hard stop at 01:00; freezes enforced | Luka | on site | ☐ On site. |
| E7 | Team: who attends? Send the team the venue plan + roles by Thu | Luka | Thu | ☐ Missing: attendee list and the team message (Luka, Thu). |

## F. Saturday 10:00–11:30 (first 90 minutes)
- **10:00** Check in. Table with a socket. Join the Wi-Fi. `ssh -v` to the VM at once (port 22 test). If blocked: tell the organisers and use the hotspot.
- **10:15** VM: `nvidia-smi`, `which tmux`, `df -h`, `python -V`, `pip download` test, clock.
- **10:30** Copy over the tarball + wheelhouse in the background (scp; check md5).
- **10:40** Introduction: **photograph every slide.** Note the time limit, whether model load counts, GPU at inference, output format, metric, how rounds combine, who rivals A/B are, ties, what the responses contain, the upload method, the last-vs-best rule, the size limit, the user model, the no-pick option, the collision rule, whether speed counts.
- **10:50 Q&A:** anything from A1–A4 still unanswered, VM access over breaks and overnight, jobs persisting, what the inference VM has installed.
- **11:10** `bash venue/bootstrap.sh`. Not green by 11:20 → Plan B (offline wheels).
- **11:20** `bash venue/profile.sh DATA` + the leak check (several events per user?). Pick the H-row.
- **11:30** `run.sh r0` in tmux. A valid submission by 12:00. Then climb.
