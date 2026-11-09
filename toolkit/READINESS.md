# Saturday readiness checklist (Huawei TechArena Phase 2, Dublin, 14–15 Nov)

One list for every base we know about. Sources: a pre-mortem by an independent agent (9 Nov) that read SCENARIOS, CHEATSHEET,
STATE, ROLES, PRESENTATION, REHEARSAL and the FAQ; zero's GPU runs; the red-team review; Luka's questions (user threshold,
race conditions). **Owner** = who makes it happen. **Due** = the latest date. zero tracks status in ops #4 and updates this file.
Status: ☐ open · ◐ in progress · ☑ done.

## A. Rules: could get us disqualified (ask the organisers in writing BEFORE relying on them)
| # | Item | Owner | Due | Status |
|---|---|---|---|---|
| A1 | **May competition data or responses leave the VM** (to the laptop, to a laptop AI chat, to other machines)? Until answered: only numbers Luka types leave the VM; no event data goes to any agent or box | Luka (email, draft in ops `drafts/`) | Tue 10 Nov | ☐ |
| A2 | **May any off-VM machine compute** for us during the event (overnight analysis, the fleet)? Until answered: no | Luka (same email) | Tue | ☐ |
| A3 | **May registered teammates who are not on site help remotely**, and how? | Luka (same email) | Tue | ☐ |
| A4 | **Are Phase 1 data, offline-chosen hyperparameters and our pre-written code allowed?** (No pre-trained weights in any case) | Luka (same email) | Tue | ☐ |
| A5 | **The laptop AI can never touch the VM.** The agent settings deny ssh/scp/rsync/sftp. The VM key is a new ed25519 with a passphrase, loaded only in a separate terminal where no agent runs | prep-agents (settings) + Luka (key) | Thu | ☐ |
| A6 | **No token ever on the VM.** Code goes over as a `git archive` tarball by scp + md5 check (supersedes "git clone on the VM") | prep-agents (`venue/make_tarball.sh`) | Wed | ☐ |
| A7 | **The repo bundle holds no model or data files** (.pt/.cbm/.npz/.parquet/.csv). Audit script in `venue/check.sh` | prep-agents | Wed | ☐ |
| A8 | Never discuss methods with other teams. Never look at their screens or files | Luka | on site | ☐ |
| A9 | Credentials only on paper or in a password manager. Never paste them into an AI chat or the team chat | Luka | on site | ☐ |

## B. Access and setup (the 20-min slot, 11:10–11:30)
| # | Item | Owner | Due | Status |
|---|---|---|---|---|
| B1 | `venue/bootstrap.sh` + `profile.sh` + `run.sh r0` green from a fresh tarball on a fresh Ubuntu 24.04 + CUDA 13 machine | marsellus (`marsellus/venue`), winston review | Wed | ◐ |
| B2 | **Thursday drill: Luka types bootstrap plus one full round** on a fresh Vast H100 image, with a stopwatch. Target <10 min to a valid R0 | zero (rents) + Luka | Thu | ☐ |
| B3 | Slim wheelhouse (only what's missing; never reinstall the provided torch), tested against a preinstalled torch. Copies on **the laptop and a USB stick** | marsellus + muthur | Thu | ☐ |
| B4 | Port 22 blocked or a captive portal: ask the organisers for the port, bastion or web console. Phone hotspot with data. `ServerAliveInterval=30` in `~/.ssh/config` | Luka | Fri | ☐ |
| B5 | First-login checks: `nvidia-smi`, `which tmux` (nohup fallback), `df -h`, `python -V`, internet test (`pip download`), clock | `venue/profile.sh --vm` | Wed | ☐ |
| B6 | Pastes: move files by scp, never by pasting code. Quoted heredocs only (`<<'EOF'`). Know the US layout for a web console | Luka | on site | ☐ |
| B7 | Laptop clock on Europe/Dublin (UTC in November). Take deadlines from the organisers' clock | Luka | Fri | ☐ |

## C. Submissions
| # | Item | Owner | Due | Status |
|---|---|---|---|---|
| C1 | `venue/check.sh` runs the bundle with `env -i`, `CUDA_VISIBLE_DEVICES=` (CPU only), from another directory, with no network (`unshare -n`), timed against the limit, and writes an md5 manifest | marsellus (`venue`), winston tries to break it | Wed | ☐ |
| C2 | Native model formats only (.cbm, xgb .json, torch state_dict). Relative paths. No training data read at inference | marsellus | Wed | ☐ |
| C3 | Bundle naming `r{N}_{githash}_{HHMM}` + one manifest line in `scores.tsv`. Ask: how do we upload, does the last or the best submission count, is there a size limit? | prep-agents (script) + Luka (ask) | Wed / Sat | ☐ |
| C4 | A valid baseline is submitted by T+60 every round. Freeze 30 min before each deadline | Luka | on site | ☐ |
| C5 | Race conditions in our scripts: two jobs on one OUT, kill -9 mid-write, a half-done re-run, the limit hitting mid-write, the GPU busy. Each must be safe or refuse clearly | winston | Thu | ☐ |
| C6 | Data quirks: string/int IDs, duplicate users, empty histories, unseen or changing item IDs, timezones, extra/missing columns, all handled. Machine quirks: few cores, noexec `/tmp`, no internet/GPU, low RAM, strict output format | winston | Thu | ☐ |

## D. Modelling and strategy
| # | Item | Owner | Due | Status |
|---|---|---|---|---|
| D1 | Scoring hypotheses H1–H7 (+ H8 user threshold, H9 collisions, H10+ simulator mechanics) mapped to first moves | marsellus (SCENARIOS) | Thu | ◐ |
| D2 | Sim covers user models U1 soft MNL / U2 hard threshold argmax / U3 threshold + uniform / U4 position bias × bot / clone / adaptive rivals × collision rules. Report the most robust policy | marsellus (`market-v3`) | Thu | ◐ |
| D3 | **Round-1 diagnostic script** (<2 min on the laptop, **only if A1 allows; otherwise on the VM**). It reports which user model, the no-pick rate, calibration, collisions, the noise SE, and how well each model predicts the simulator (simulator identification) | marsellus | Thu | ☐ |
| D4 | Noise floor: a change smaller than 2 SE between rounds counts as no information. Change at most one policy knob per round | Luka (rule on cheat sheet) | on site | ☐ |
| D5 | GBDT default CatBoost GPU → XGBoost GPU → LightGBM CPU; SASRec fp32, sized on the real data in round 1 (measured: `gpu_smoke/RESULTS.md`) | marsellus (`scorer-v2`, `sasrec-v2`) | Wed | ◐ |
| D6 | Objective switch (pick / play / replay / weighted), new-item scorer, stateless learner, calibration, value-ordered anytime, seeded tie-break | marsellus lanes | Thu | ◐ |
| D7 | Time-box rule: if a rung isn't valid by its deadline, ship the previous rung. No sunk cost | Luka (cheat sheet) | on site | ☐ |

## E. People, logistics, presentation
| # | Item | Owner | Due | Status |
|---|---|---|---|---|
| E1 | Cheat sheet page 3 + `coord/ROLES.md` rewritten for **one typist + a laptop AI reviewer** (the builder never reviews: the AI gets the diff, the check output and the gate result) | marsellus (text) + Luka & Adarsh (ROLES) | Thu | ☐ |
| E2 | Deck 90% done by Sat night and rehearsed once with a timer. PDF on USB. Answers drafted for: what we built before vs on site, how AI was used, the policy rationale, numbers per round | marsellus (deck) + Luka (rehearse) | Fri / Sat | ◐ |
| E3 | **Luka's code walkthrough on Thursday**: he can explain every module aloud (the jury will ask) | Luka + marsellus | Thu | ☐ |
| E4 | Kit: laptop + charger, **2 Type G (Irish) adapters**, a small power strip, USB-C → HDMI adapter, USB stick (tarball, wheelhouse, deck PDF, cheat sheet, public SSH key), phone hotspot data, printed cheat sheet (4 pages), ID + invitation | Luka | Fri | ☐ |
| E5 | Travel: arrive Friday (by 16:00 if flying), stay walking distance from Clayton Hotel Cardiff Lane, check-in Sat 10:00 | Luka | Fri | ☐ |
| E6 | Stamina: eat at lunch and dinner; the overnight job is launched by 20:30 (if allowed); hard stop at 01:00; freezes enforced | Luka | on site | ☐ |
| E7 | Team: who attends? Send the team the venue plan + roles by Thu | Luka | Thu | ☐ |

## F. Saturday 10:00–11:30 (first 90 minutes)
- **10:00** Check in. Table with a socket. Join the Wi-Fi. `ssh -v` to the VM at once (port 22 test). If blocked: tell the organisers and use the hotspot.
- **10:15** VM: `nvidia-smi`, `which tmux`, `df -h`, `python -V`, `pip download` test, clock.
- **10:30** Copy over the tarball + wheelhouse in the background (scp; check md5).
- **10:40** Introduction: **photograph every slide.** Note the time limit, whether model load counts, GPU at inference, output format, metric, how rounds combine, who rivals A/B are, ties, what the responses contain, the upload method, the last-vs-best rule, the size limit, the user model, the no-pick option, the collision rule, whether speed counts.
- **10:50 Q&A:** anything from A1–A4 still unanswered, VM access over breaks and overnight, jobs persisting, what the inference VM has installed.
- **11:10** `bash venue/bootstrap.sh`. Not green by 11:20 → Plan B (offline wheels).
- **11:20** `bash venue/profile.sh DATA` + the leak check (several events per user?). Pick the H-row.
- **11:30** `run.sh r0` in tmux. A valid submission by 12:00. Then climb.
