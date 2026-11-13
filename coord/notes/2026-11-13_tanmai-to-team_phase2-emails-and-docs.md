# Phase 2: what the organisers sent us (summary of the 13 Nov emails and docs)

From: Tanmai (with Claude), 13 Nov 2026, 21:00. For everyone. Read before 10:00 tomorrow.
No action needed from anyone except what is under "Before we arrive". I have left out the private portal
link and anything secret. Get those from the email or from Luka.

## TL;DR
- **Where:** Clayton Hotel Cardiff Lane, Meeting & Events Centre, Grand Canal Suite, Level 1,
  Sir John Rogerson's Quay, Dublin Docklands, D02 YT21.
- **When:** Sat 14 Nov, registration 10:00. Sun 15 Nov, Round 3 starts 10:00. Everyone must attend in person,
  with no remote option.
- **4 rounds.** Each one goes: data released → we train → we submit `model.zip` → it runs once after the deadline on a
  sealed H100 box, **240 s wall clock including imports and loading weights**, no network → score → that round's
  picks are released as training data.
- **Score per row** = P(our item chosen | the user clicks something on the pooled slate of all teams). This is an
  expected value, so luck plays no part. If two teams offer the same item, both get the full credit. A missing row,
  or an item outside its `[valid_from, valid_to)` window, scores 0.
- **Yield batches as we go.** Everything yielded before a crash or timeout still counts. A duplicate rowid or an
  off-catalogue itemID stops the run (`invalid_output`), but earlier batches are kept.
- **Packages:** the environments are frozen. The scoring box has only the listed packages. If you
  `pip install` something on our VM, `check-submission` will still pass but scoring will fail on the import,
  and the round counts 0. If we need something extra, vendor it inside the ZIP.

## Agenda (from the organisers' agenda PDF)
| Sat 14 Nov | | Sun 15 Nov | |
|---|---|---|---|
| 10:00–10:30 | Registration, inaugural address | 10:00–13:00 | **Round 3** (3 h) |
| 10:30–10:50 | Intro, opening speech, challenge intro | 13:00–14:00 | Lunch |
| 10:50–11:10 | Q&A | 14:00–16:00 | **Round 4** (2 h) + presentation prep |
| 11:10–11:30 | Laptop setup and technical prep | 16:00–17:00 | Tea and networking (top 6 announced 16:30) |
| 11:30–13:00 | **Round 1** (part 1, 1.5 h) | 17:00–18:30 | Finalist presentations |
| 13:00–14:00 | Lunch | 18:30–18:50 | Talk by a previous winner, intro to IRC |
| 14:00–15:30 | **Round 1** continued (1.5 h) | 18:50–19:20 | Awards |
| 15:30–16:00 | Tea | 19:20–19:30 | Closing speech, group photo |
| 16:00–19:00 | **Round 2** (3 h) | 19:30–21:30 | Gala dinner |
| 19:00–20:00 | Dinner | | |

Round 4 is the shortest (2 h) and shares its slot with presentation prep, so we should plan for that.
The agenda is marked "Huawei Proprietary – Restricted Distribution". Keep it inside the team.

---

## Separate section: what each email and document says

### Email 1: "Huawei Ireland Tech Arena: Phase 2 in Dublin" (BeMyApp, 13 Nov 11:17)
It addresses us as team **Learn2RecSmartly**. It covers:
- that all members must attend in person
- the venue (above)
- links to the agenda and the challenge instructions
- our private platform link

That link has been reset. Today it still shows Phase 1, and Phase 2 opens on it on the morning of 14 Nov.
Keep the link confidential and don't publish the team on the platform.

### Email 2: "Important Information: Python Environment and Technical Guidelines" (organisers, 13 Nov 15:43)
The environments are finalised and cannot be changed before the competition. It has two attachments:
- `phase2-image-packages.txt`
- `participant-README.pdf`

A copy of the README will also be on the VMs.

### `phase2-image-packages.txt`
- Image `phase2-image-v1`, Python 3.12, with two venvs: `/opt/techarena/venvs/torch` (207 packages, **the scoring
  default**) and `/opt/techarena/venvs/tensorflow` (196 packages).
- Both venvs have numpy 2.5.4, pandas 3.1.1, polars 2.1, scipy 1.18.1, scikit-learn 1.9.1, **lightgbm 4.7.0**,
  xgboost 3.4.1 and catboost 1.2.10.
- The torch venv also has torch 2.11.0+cu128.

### `participant-README.pdf` (VM and submission guide)
- **Machine:** H100 80 GB, 16 vCPU, 200 GB RAM, 300 GB disk, Ubuntu 24.04.
  - No sudo except `sudo check-submission`.
  - Internet only for pip and the portal.
  - SSH sessions, commands, DNS and web requests are logged.
  - The VM is deleted after the finale, so copy off anything we want to keep before the last round closes.
  - git, tmux, htop, nvtop and zip are installed. Use tmux for long training runs.
- **Commands:**
  - `techarena-submit login '<team link>'` (once)
  - `techarena-data`: data goes to `~/data/round-N/`. `--force` downloads everything again.
  - `source /opt/techarena/bin/activate-torch`
  - `sudo check-submission model.zip`: runs on a 120-row sample in the real container. It checks that the ZIP
    runs, not how fast it is.
  - `techarena-submit [--yes] model.zip`: we can submit as many times as we like, and only the latest one counts.
- **model.zip:**
  - `solution.py` at the root (or inside one single top folder).
  - Optional `environment.txt` containing `torch` or `tensorflow`.
  - Weights and modules inside the ZIP.
  - Limits: 5 GB zipped, 20 GB extracted, 10,000 files, no symlinks, no password.
  - The file system is read-only except `/tmp` (4 GB). The ZIP folder is the working directory and is on the
    Python path.
- **Interface:** `def predict(data_dir, batch_size)` is a generator that yields `[(rowid, itemID), ...]`, both as
  strings. It must give exactly one item per rowid. A round has about **75,000 rows**. Time it locally with
  `time python -c "import solution; ..."` on `~/data/round-1/phase-2-round-1-input`.
- **Data directory:**
  - `x_pred.csv/.parquet` (rowid, user_id, timestamp)
  - `catalog.csv/.parquet` (itemID, valid_from, valid_to)
  - `feedback.jsonl` (canonical: event_id, user_id, timestamp, displayed_items, clicked_item or null)
  - `feedback_long.csv/.parquet` (one row per impression, with clicked 0/1)
  - `round_config.json` (manifest with SHA-256 hashes; the canonical file wins if formats disagree)
- **Gotchas:**
  - The item vocabulary is the round's `catalog.csv`. Training data covers only part of it.
  - The user universe is open, so expect cold-start users. Never size embeddings from training data alone.
  - Feedback files are cumulative snapshots. Don't concatenate them across rounds; use the current one.
  - `displayed_items` order means nothing, so don't build position features.
  - `pd.read_json(lines=True)` turns timestamps into datetime64. Pass `convert_dates=False`.
- **Errors:**
  - `invalid_submission`: bad ZIP layout.
  - `crashed`: check the log, or run predict in plain Python to get the traceback.
  - `timeout`
  - `invalid_output`: unknown item or duplicate rowid.
  - `login failed`: save the new link from the team page.

### Phase 2 challenge instructions (`phase2instr.pdf`, Drive)
- It explains the same round cycle and the scoring formula: `100 · mean over rows of P(our item | click)`.
- We get an initial labelled dataset before Round 1. After each round, that round's slates and clicks/no-clicks
  are released to all teams. Adapting round over round is described as "the core challenge".
- No-click events are real signal. Order the work so the most confident predictions are yielded first.
- **SSH:** they give one private key per team through the platform. It is key-based only, and the user is
  `team_<name>`. Run `chmod 600` on the key and add a `Host phase2-vm` alias to `~/.ssh/config`.
  **Never commit the key or paste it into chat tools.** Report a leak and they rotate the key with no penalty.

### Where the docs disagree (the README is newer, so trust it)
- **Total score:** the instructions say it's the sum of the 4 rounds, and the README says it's the average.
  Both give the same ranking.
- **Time limit:** the instructions say it covers "only your code". The README says the 240 s includes Python
  start-up, imports and loading weights. Plan for the README.
- **Extra packages:** the instructions mention installing from `requirements.txt`. The README says the scoring box
  has only the listed packages, so vendor anything extra into the ZIP.

## Before we arrive
- Check that `marsellus/venue-v2` `solution.py` (PR #59/#63) matches the README: the generator signature, string
  pairs, and the availability window.
- Bring laptops with an SSH client working. Windows users: use OpenSSH plus `icacls`, or PuTTY.
