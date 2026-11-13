# Phase 2 cheat sheets (print pages 1, 2, 3, 3b and 4; page 3 takes two sheets)

Sources: `coord/STATE_PHASE2.md` (organisers' email of 2026-11-06, Phase 1 measurements), ops `standards/EXPERIMENTS.md`,
ops `lessons/2026-11-huawei-techarena.md`. **UNVERIFIED** marks things we have not confirmed.
**Pages 3 and 3b were rewritten on 13 Nov** for the organisers' real Phase 2 process (their PDF, confirmed 13 Nov):
a `model.zip` with `solution.py`, a 4-minute clock, and full credit for every team offering the same item. The old
page 3 (an `scp`-ed bundle and `venue/run.sh mask`) described a submission format that no longer exists; page 3 is
what to type.

---

## Page 1: Venue rules and simulator facts

**Rules (organisers' email).** Breaking these can disqualify us.
- **No autonomous agent touches the VM.** No auto-SSH, no agent running tests, no agent fetching logs. VM command history is
  monitored. AI chat on laptops is fine: copy code from the laptop, and a human types or pastes every VM command.
- All training happens on the VM (H100, Ubuntu 24.04, CUDA 13.0, Python 3.12).
- A submission is `model.zip` with `solution.py` exposing `predict(data_dir, batch_size=256)`, a generator of
  `[(rowid, itemID), ...]` batches, run on the round's data in an isolated sandbox (read-only data, no network) with a
  **4-minute clock** (model load included). Each yielded batch is final; missing rows score 0. **A duplicate rowid or an
  itemID not in the round's catalogue stops the run**; an item outside its `[valid_from, valid_to)` window scores 0.
  Build it with `venue/solution/build_zip.sh` and always run `check_local.py` before submitting (page 3).
- Four rounds; the final score is the SUM of the round scores, and skipping a round scores 0. Only the last upload before
  each deadline counts. Selected teams present to a technical jury, with Q&A.
- Never use other teams' outputs or work.

**Phase 1 simulator facts.** They may carry over if the generator is related (UNVERIFIED for Phase 2).

| Fact | Number |
|---|---|
| User tastes | isotropic, no archetypes |
| A 1-click user's taste direction vs their future clicks | cos ≈ 0.37 (0.46 at 2 clicks, 0.52 at 3) |
| Exposure sampler | roughly user-independent |
| A no-click slate's information | ~1/15 of a click |
| Item vectors | pinned by impressions (~0.1 click-equivalent each) |
| Only feature family that held on public | the recommender's exposure taxonomy (user segment × item group: L22 / SRS10c) |
| Blend vs best single model | blend +0.0015 AUC; a hero model was −0.0022 |

**Check on day 1: does the test set have several events per user?** If it does, a later event's click history can
reveal the labels of that user's earlier test rows (found in the rehearsal design, 8 Nov; on synthetic data the flag alone gave AUC 0.81).
That's a data leak. **Don't build on it.** Tell Luka, who decides whether to raise it with the organisers. It could also
make our own validation look too good if the validation split has the same structure.

**Phase 2 task (FACT: organisers' opening webinar, `docs/huawei_opening_webinar.pdf` slides 6 and 8):**
- *"Which item should your agent offer?"* Given *"a simulated marketplace and user histories"*, build *"a recommendation
  agent competing for user choice"*.
- For the same listener, our agent and rival agents each make **one offer**, and the simulated user responds to the offers.
- **Four rounds:** develop (initial data + feedback) → submit (*"models collected"*) → evaluate (*"run on new data"*) →
  *"release responses"* → learn for the next round. *"Start with a baseline. Improve quality and efficiency with each round."*
- Phase 1's p(click | history, item) is the building block. A logged click reflects both preference AND exposure, so
  correct for exposure when learning from released responses (Schnabel et al. 2016, propensity weighting).
- Reading list: SASRec, TIGER, HSTU, Schnabel 2016. Still unknown: the scoring rule, the number of rivals, the offer
  constraints and the time limit; all are revealed on site.

---

## Page 2: Gate rules (nothing ships without the gate owner)

1. **Pre-register** the change, its settings, the metric and the pass rule *before* any result is read.
   `toolkit.valid.preregister(...)`. A weight chosen after seeing results is fitting noise.
2. **Decide on the metric that decides the offer: the PAIRED CHOSEN RATE with a SEED BAG, not AUC** (9 Nov, scorer v2:
   AUC rose while the chosen rate didn't move). Average ≥ 3 model seeds per arm (`n_seeds=3`), compare the same
   users/requests, and include the between-fit variance in the SE. A single refit changes 23–42 % of picks.
   **Paired control:** the same pipeline and seeds with the change off.
3. **Select / confirm halves**, split by group. P(better) ≥ 0.85 on **both**. `toolkit.valid.gate(...)`
4. **Noise cost:** a new column at weight g costs ≈ k·g² even when useless. Require Δ ≥ 2× that cost. `noise_cost(...)`
5. **Transfer** (Phase 1 priors; re-fit from the first on-site scores):
   - val-backed ≈ 0.9;
   - within-group re-rank ≈ 0.35;
   - later-cut-only ≈ **0**, so price it at 0.
6. **Never submit on a local metric alone.** Log every external score next to its prediction in one table.
7. **Saturation:** after ~15 straight failures, stop tweaking. Audit the pipeline or find new information.
8. Check the ledger before starting an idea. About a third of Phase 1 ideas re-tested closed work.

---

## Page 3 (two sheets): the venue, step by step. Type each line in order; check what you should see.

**The submission is a `model.zip`, not a bundle folder.** Inside it, at the zip root: `solution.py` with
`predict(data_dir, batch_size=256)` yielding `[(rowid, itemID), ...]`, the model files, and `requirements.txt`
(installed **before** the clock starts). 4-minute wall clock on an H100, our code only. Batches are saved as they are
yielded; missing rows score 0. **FATAL, the run stops:** a duplicate rowid, or an itemID not in the round's catalogue
(earlier batches are kept). An item outside its `[valid_from, valid_to)` window at the row's timestamp scores 0 for
that row. Round score = 100 × mean P(our item chosen | a click on the pooled slate); 4 rounds, final = the sum.
**Several teams may offer the same item and each gets full credit**, so there is no collision avoidance and no team
column: the policy is **plain greedy lane A**. Skipping a round = 0. Only the last upload before each deadline counts.

Code: branch **marsellus/sheet-v2** (from `marsellus/solution`), `venue/solution/`. Luka types every VM command.
**No agent on the VM.** Never `/tmp`. `<…>` = fill in on the day. **→ D#** points at page 3b.
`CHECK PASS` = safe to submit. `CHECK FAIL` = never submit; send the previous `model.zip` instead.

Tested on this box on 13 Nov (4 cores, 15 GB, `$HOME/e2e_logs/sheet/`): `make_round.py` → `build_zip.sh` →
`check_local.py`, on int ids, on string ids + ISO timestamps + null/NA quirks, on a **read-only** data dir, and at
50k rows / 1.9M history rows. Every `→` line below is copied from that run.
**UNTESTED here (we cannot run them):** everything `ssh`, `techarena-submit`, `techarena-data`, `check-submission`,
and `bootstrap.sh` on the VM (its `READY` line is from the 10 Nov rehearsal).

### Part 1 — the VM and the repo (S1–S7)

**S1. Log in** (laptop PowerShell): `ssh -i $HOME\.ssh\techarena_ed25519 -p <PORT> <USER>@<IP>`
→ a shell prompt on the VM. **UNTESTED.** The SSH key is team-only: never paste it into a chat tool.

**S2.** `tmux new -s ta` → a green bar at the bottom. After an SSH drop: log in (S1), then `tmux attach -t ta`.

**S3. Make a deploy key on the VM:**
`ssh-keygen -t ed25519 -f ~/.ssh/deploy -N "" -C techarena-vm && cat ~/.ssh/deploy.pub`
→ one line `ssh-ed25519 AAAA… techarena-vm`.

**S4. On the laptop browser:** GitHub → Lukallo/Huawei-TechArena-2026 → Settings → Deploy keys → Add deploy key.
Paste the S3 line, title `techarena-vm`, **leave "Allow write access" unticked**.

**S5. Clone** (one line; `<BRANCH>` = **`venue-v2`**, the release tag = main 6392155e):
`cd ~ && GIT_SSH_COMMAND="ssh -i ~/.ssh/deploy -o StrictHostKeyChecking=accept-new" git clone --branch <BRANCH> --depth 1 git@github.com:Lukallo/Huawei-TechArena-2026.git tk && cd ~/tk && git log --oneline -1`
→ a "detached HEAD" note (normal), then `6392155 Merge pull request #59 ...`.
Clone fails or hangs > 1 min (GitHub unreachable) → **Plan B** (end of this page), then continue at S6.

**S6. Install:** `VENUE_OPT_BUDGET=0 bash venue/bootstrap.sh`
→ a package table, then `READY  (bootstrap …s)  PY=/…/venue_work/venv/bin/python` (152 s at the 10 Nov rehearsal).
Lines `optional: budget 0s used up, skipping …` and `missing (optional: …)` are **fine to ignore**: the submission
needs only numpy + lightgbm (+ polars at build time). `NOT READY` with `PyPI: unreachable` → **Plan B**.
No root on the VM: if `bootstrap.sh` cannot make a venv, `VENUE_PY=$(command -v python3) VENUE_INSTALL_INTO_PY=1 bash venue/bootstrap.sh`.

**S7.** `. ~/venue_work/env.sh && echo $PY` → the python path. **Do S7 again in every new terminal or tmux window.**

### Part 2 — their data, and the schema check BEFORE anything else (S8–S11)

**S8.** `techarena-submit login '<link from the organisers>'` → a success line. **UNTESTED.**

**S9.** `techarena-data` → it writes `~/data/round-1`. **UNTESTED.** Then
`ls -la ~/data/round-1 && cat ~/data/round-1/round_config.json`
→ `catalog.csv`, `x_pred.csv`, an event `*.jsonl`, a flat long `*.csv`, `*.parquet` copies, `round_config.json`;
the manifest lists each file with its row count and SHA-256. CSV/JSONL is canonical; ignore the Parquet copies and
the flat long table. The data dir is read-only — that is fine, nothing writes into it (**verified**).

**S10. SCHEMA CHECK. Do this before you build anything.** One line:
`cd ~/data/round-1 && head -2 x_pred.csv && head -2 catalog.csv && head -1 $(ls -S *.jsonl | head -1) | cut -c1-300`
→ on our synthetic round this printed:
```
rowid,user_id,timestamp
1,51825,1737936015
itemID,valid_from,valid_to
1000,1734739200,1737987272
{"event_id": 38396, "user_id": 50033, "timestamp": 1737331200, "displayed_items": [1174, 1373, …], "clicked_item": 1135}
```

**S11. Compare those headers with the knobs:** `sed -n '36,76p' ~/tk/venue/solution/solution.py`
→ the block between the two `EDIT ON THE DAY` rules: `ID_OUTPUT`, `ROWID_OUTPUT`, `COLS` (catalog: item /
valid_from / valid_to; x_pred: rowid / user / ts; events: event / user / ts / displayed / clicked) and `FILES`.
**Every header in S10 must appear in the matching `COLS` list, and every file name in `FILES`.** Matching is
case-insensitive and first match wins.
- **A name differs** → `nano ~/tk/venue/solution/solution.py` and put the venue's name **first** in that list, e.g.
  `"ts": ["event_time", "timestamp", "ts", "time"]`. Then also pass it to the checker at S14:
  `--item-col <name>` / `--rowid-col <name>` / `--ts-col <name>`.
- **A file name differs** (e.g. `catalogue.csv`, `predict.csv`) → add it to the matching `FILES` list. If you miss
  this, S13 stops with `FileNotFoundError: no catalogue file ['catalog.csv', 'catalogue.csv'] in …; edit FILES`
  (**verified**).
- **Why this step is first:** a wrong x_pred column does **not** crash — it degrades silently. With `timestamp`
  renamed, the run still finished but printed
  `!! 10000 x_pred rows without a usable timestamp: using round_config reference 1737936000.0`, then `warm 0`, and
  ended `CHECK FAIL  10000/10000 rows, invalid 7196, …` (**verified**). Treat any `!!` line as a schema bug. → **D1**

### Part 3 — build, check, submit round 1 (S12–S16)

**S12.** `D=~/data/round-1 && echo $D` → the round folder. Everything below uses `$D`.

**S13. Build the zip:** `bash ~/tk/venue/solution/build_zip.sh $D - --out ~/model.zip`
(`-` = no extra events; round 1 has no earlier feedback.) → a `prepare:` line, the lane A training lines, then
```
== build_zip: <md5>  /…/model.zip  448K  in 6s
   next: <PY> …/check_local.py /…/model.zip /…/round-1
```
**Read the `prepare:` line:** it echoes the column names the builder resolved — `"catalog_cols": {"item": "itemID",
"valid_from": "valid_from", "valid_to": "valid_to"}` and `cols {'event': 'event_id', 'user': 'user_id', 'ts':
'timestamp', 'displayed': 'displayed_items', 'clicked': 'clicked_item'}`. Wrong names there = go back to S11.
Build time on this box: **6 s** at 380k history rows, **225 s** at 1.9M rows on 4 cores. The VM has far more cores;
if it still looks slow → **D2**. `TRAINING FAILED` or `PREPARE FAILED` → **D2** / **D1**.

**S14. Check it locally — this is the gate:** `$PY ~/tk/venue/solution/check_local.py ~/model.zip $D`
(add `--item-col/--rowid-col/--ts-col` if S11 said so) → the solution's own log, a table, then
```
CHECK PASS  10000/10000 rows, invalid 0, dup 0, not-in-catalogue 0, first batch 1.2s, wall 3.2s (timeout 240s)
```
**It must say `CHECK PASS` and `rows_yielded == unique_rowids`.** This runs `predict` in a fresh process with the
real 240 s limit and checks exactly what the venue calls FATAL: duplicate rowids, items off the catalogue, items
invalid at the row's time, and missing rows. Anything else → **F1–F4** below. Inference wall on this box: 3.2 s at
10k rows, **16.1 s at 50k rows** — the 4-minute budget has a lot of room.

**S15. Their checker:** `sudo check-submission ~/model.zip` → pass/fail plus logs; there is no score. **UNTESTED.**
If it fails but S14 passed, the difference is in their harness, not our output: read its log and → **D1**.

**S16. Submit:** `techarena-submit ~/model.zip` → an upload confirmation. **UNTESTED.**
**Submit as soon as S14 passes, then improve and submit again** — only the last upload before the deadline counts,
and a round with nothing submitted scores 0.

### If something fails (one line each)

- **F1 — duplicate rowid / item off the catalogue.** `check_local.py` catches both *before* you submit
  (`duplicate_rowids` / `not_in_catalogue` non-zero): never submit that zip; send the previous round's `model.zip`.
- **F2 — timeout.** `CHECK FAIL …, wall 2.0s (timeout 2s)` with `finished False` and fewer rows yielded than
  `unique_rowids`: `solution.py`'s own deadline (`budget_s` 200 s, `margin_s` 20 s) should prevent this, so a real
  timeout means the data is far bigger than ours → **D3**.
- **F3 — training too slow.** Re-run S13 with `--fast`, or reuse the last round's model with
  `--from <earlier bundle>`. **But check first:** `--fast` only caps boosting rounds, and at 1.9M rows early
  stopping already stopped at `best_iter 66`, so `--fast` saved nothing (223 s vs 225 s, **verified**) → **D5**.
- **F4 — a crash, or no time left.** Submit the previous round's `model.zip` unchanged. It is safe: `solution.py`
  reads the round's own `catalog.csv` and `x_pred.csv` at predict time, so it cannot emit an off-catalogue item.
  **Verified:** the round-1 zip (int ids) scored `CHECK PASS 3998/3998, invalid 0, not-in-catalogue 0` against a
  completely different round with **string** ids and ISO timestamps.

### Part 4 — rounds 2, 3 and 4 (S17–S20). Same four commands every round.

Feedback is **cumulative**: a later round's event file repeats earlier events. `solution.py` and `prepare.py`
deduplicate by `event_id` (**verified**: `22749 duplicate event_ids dropped`), so passing both files is safe.

**S17.** `techarena-data` → `~/data/round-N`. **UNTESTED.** Then `D=~/data/round-N && echo $D`, and **redo S10**
(the schema can change between rounds; it takes 10 seconds).

**S18. Rebuild on the new feedback, keeping the earlier events:**
`bash ~/tk/venue/solution/build_zip.sh $D ~/data/round-$((N-1)) --out ~/model_rN.zip`
(the second argument is a file *or a folder* of extra event JSONL; use `-` if the round folder already carries
everything). → the same `== build_zip:` line, with a larger `history_rows` in the manifest.

**S19.** `$PY ~/tk/venue/solution/check_local.py ~/model_rN.zip $D` → **must end `CHECK PASS`**.

**S20.** `sudo check-submission ~/model_rN.zip`, then `techarena-submit ~/model_rN.zip`. **UNTESTED.**
**Submit something in every round** — skipping one costs the whole round. **Submit early, then improve**: build and
submit a `--fast` zip as soon as the data lands, then spend the rest of the round on a better one and re-submit.

### The venue-v1 fallback is gone

`venue/run.sh r0` (and `r1`, `r2`, `mask`, `r0lite`) builds a **bundle folder** in our old market format, from a
`history.parquet` that an adapter had to write. The organisers accept only a `model.zip` with `solution.py`, so
**`build_zip.sh` is the only submission path.** The fallback is now: a zip built with `--fast`, and below that the
previous round's zip (F4). The rest of `venue/` still earns its keep: `bootstrap.sh` (S6), `profile.sh --vm` for a
first-login hardware check, and `build.py`, which `build_zip.sh` calls to train.

### Plan B: GitHub unreachable from the VM (instead of S3–S5)
Laptop, Git Bash in the repo clone: `git fetch origin --tags && bash venue/make_tarball.sh --ref venue-v2 ~/tk_venue.tgz`
→ `bundle … md5 <M>  version: <sha> <ref>`. Same Git Bash:
`scp -P <PORT> -i ~/.ssh/techarena_ed25519 ~/tk_venue.tgz ~/tk_venue.tgz.md5 <USER>@<IP>:~/`. VM:
1. `cd ~ && md5sum -c tk_venue.tgz.md5` → `tk_venue.tgz: OK` (else scp again)
2. `tar -xzf tk_venue.tgz && cd tk && md5sum -c --quiet MANIFEST.md5 && cat VERSION` → silent, then the version line
3. `grep -v '  VERSION$' MANIFEST.md5 | md5sum` → **`a8b410bc4efc7c98487fc50dc7d2a62b`** (venue-v2 built with `make_tarball.sh`;
   build-independent; any other value = wrong code)

Continue at S6.

### Afterwards
Delete the deploy key: GitHub → Settings → Deploy keys → `techarena-vm` → Delete.

### Box E: the laptop-AI reviewer (second pair of eyes; never touches the VM)
The builder never reviews their own work. Before every submission, paste into a fresh chat (start with
`AI_DRIVER_PROMPTS.md` block 0). **Paste:** the round's rules; the `== build_zip:` line and the `manifest:` JSON; the
whole `check_local.py` table and its `CHECK` line; for a code change, the `diff -u`. **Never:** the SSH key or
command, passwords, raw data rows, anything from another team.

1. *Schema:* "Here are the first two lines of x_pred.csv and catalog.csv and one event line, and the `COLS`/`FILES`
   block of solution.py. Does every column and file name resolve? Which exact edit, if not?"
2. *Broken:* "Command: … Last 30 lines: … Smallest fix as a diff, plus one command to confirm it."
3. *GO / NO-GO:* "I am about to submit. build_zip manifest, the full check_local table, the round's rules: … Check:
   CHECK PASS; rows_yielded == unique_rowids; duplicate_rowids, not_in_catalogue, invalid_at_time, bad_shape,
   unknown_rowids all 0; finished true; no `!!` line; wall well under 240 s. Answer GO or NO-GO with one reason."

---

## Page 3b (one sheet): the decisions that still exist.

Most of the old page 3b is gone. Under full credit there is no collision rule, no team label and no masking, so the
`mask` / `mnlclone` / `--value-col` switch table and every diagnose `CANDIDATE` line are moot. **The policy is plain
greedy lane A, every round.** What is left is five operational calls.

**The standing rule:** a submission that passes `check_local.py` beats a better idea that is not finished. Submit,
then improve, then submit again. Never submit a zip whose check did not end `CHECK PASS`.

### D1. The schema does not match (S10/S11, or a `!!` line, or `check-submission` fails)
| What you see | Do |
|---|---|
| a header name differs from `COLS` | put the venue's name first in that list in `solution.py`, rebuild, and pass `--item-col/--rowid-col/--ts-col` to `check_local.py` |
| `FileNotFoundError: no catalogue file […]; edit FILES` | add the real file name to `FILES` |
| `!! N x_pred rows without a usable timestamp` | the ts column did not resolve: fix `COLS["x_pred"]["ts"]`. Verified consequence of ignoring it: `invalid 7196` and `CHECK FAIL` |
| `check_local.py` PASSES but `check-submission` fails | our output is valid, so the difference is their harness: read their log, and try `ID_OUTPUT`/`ROWID_OUTPUT` = `"str"` or `"int"` (default `"auto"` copies the catalogue's dtype) |
| ids print as `1000` here but their catalogue is text | `ID_OUTPUT = "str"`; `check_local.py` reports `item_types` and `catalog_parquet_type` side by side so you can see the mismatch |

### D2. Training is too slow
Expected on this box (4 cores): **6 s** at 380k history rows, **~220 s** at 1.9M. The GBDT fit is almost all of it.
In order: (1) `--fast`, but read D5 first; (2) `--from <the previous round's bundle>` to skip training entirely and
only rebuild the zip; (3) submit the previous round's zip (F4) and keep training in a second tmux window. Run one
heavy job at a time — a build sharing cores with another ran 8–28× slower (measured, 9 Nov).

### D3. Timeout, or the run is close to the 4 minutes
The 240 s clock covers our code only; `requirements.txt` installs before it starts. `solution.py` already stops model
work at `budget_s - margin_s` (200 − 20 s from import) and gives the remaining rows the popularity fallback, so a
hard timeout means the round is much bigger than ours (16.1 s at 50k rows here). Lower `budget_s` in
`config.json`/`SETTINGS`, or cut `k_model` (50) and `k_pop` (10), rebuild, and re-check with `--timeout 240`. Confirm
with the `first_batch_s` / `last_batch_s` / `wall_s` lines, not by eye. **Never** ship a zip whose check timed out:
`finished False` and `rows_yielded < unique_rowids` means every uncovered row scores 0.

### D4. A cold-start-heavy round (many users with no history)
Users are open, so this is expected, not a fault. `check_local.py`'s `rows left N (warm M)` line gives the split —
our synthetic rounds ran ~15 % cold (`1461 cold` of 10000). Cold rows already get the model's new-item scorer and,
failing that, the most popular item **valid at that row's time**. Do nothing special. **But:** `warm 0` with a normal
catalogue is not cold start, it is a broken user or timestamp column → **D1**.

### D5. Is `--fast` worth it?
`--fast` caps boosting at 300 rounds. It helps only if the fit actually runs that many. Read the
`[gbdt] lgb on cpu: best_iter <N> in <T>s` line of the previous build: at 1.9M rows early stopping chose
`best_iter 66`, so `--fast` changed the build time by 2 s in 225 (223 s vs 225 s, **verified 13 Nov**) and cost
accuracy for nothing. **Use `--fast` for the first, get-something-in zip of a round, and for a rebuild under time
pressure. Do not expect it to rescue a slow fit — use `--from` for that (D2).**

---

## Page 4: Time budget checklist (each round)

- [ ] **T+0:** read the round's rules. Write down the **time limit**, whether model load counts, GPU at inference
      (yes/no), output format and the metric. Ask the organisers at once if any of these is unclear.
- [ ] **T+15 min:** data profiled; validation split mimics the test (same population, time gap, selection rule).
- [ ] **T+60 min:** a `model.zip` that passed `check_local.py` and `check-submission` is submitted. **A valid submission exists from now on.**
- [ ] **Profile:** `budget_table(profile_stages(...))` on the real test size. Ship stages only if total time < 0.7 × limit.
- [ ] `budget_s` = limit − (model load + 20 % margin). The isolated VM may be slower than ours.
- [ ] **Timed dry run** of the exact submission folder, from a fresh shell, on a copy of the test-shaped data.
- [ ] **Freeze 30 min** before each deadline: only gated changes, then a dry run, then submit. No last-minute heroes.
- [ ] **After scoring:** record predicted vs actual in the scores table and update the transfer factors.

**Risks to watch:**
- **GPU paths: MEASURED on an H100 with the venue's CUDA 13.0 driver** (9 Nov, `toolkit/gpu_smoke/RESULTS.md`):
  - torch 2.15 cu132 runs, faiss-gpu 1.15.1 works (61× CPU), and slatenet passes.
  - GBDT: CatBoost GPU is the fastest and has the best AUC; XGBoost GPU is 3.9× faster than CPU. The PyPI LightGBM
    wheel has **no CUDA** (a source build takes 51 s and makes it 2× faster). **Default: CatBoost GPU → XGBoost GPU →
    LightGBM CPU.**
  - SASRec: use **fp32** (bf16 was slower and lost 0.045 AUC); 7 s/epoch at 30k users / 20k items.
  - Inference for 100k users × 20 candidates: model load ≤ 0.03 s. `import torch` alone costs 1–3 s in a fresh
    process, so keep a numpy + GBDT path when the limit is tight.
  If something still fails, use CPU (`gbdt.fit` falls back automatically). Don't debug builds mid-round.
- **`check.sh` network cut:** `unshare -n` needs user namespaces, which Ubuntu 24.04 restricts for non-root users. If
  it's blocked, `check.sh` prints a WARN and runs the dry run **with** the network. That's fine: just make sure the
  agent never fetches anything (the bundle audit already refuses URLs in configs).
- **The inference VM may differ from the training VM.** Use the fewest dependencies possible; numpy + lightgbm is safest.
