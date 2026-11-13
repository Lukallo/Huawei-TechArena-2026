# Phase 2 cheat sheets (print pages 1, 2, 3, 3b and 4; page 3 takes two sheets)

Sources: `coord/STATE_PHASE2.md` (organisers' email of 2026-11-06, Phase 1 measurements), ops `standards/EXPERIMENTS.md`,
ops `lessons/2026-11-huawei-techarena.md`. **UNVERIFIED** marks things we have not confirmed.
**Pages 3 and 3b were rewritten on 13 Nov** (v2.1: the organisers' participant README, 15:50 UTC) for the real Phase 2 process:
a `model.zip` with `solution.py`, a 4-minute clock, and full credit for every team offering the same item. The old
page 3 (an `scp`-ed bundle and `venue/run.sh mask`) described a submission format that no longer exists; page 3 is
what to type.

---

## Page 1: Venue rules and simulator facts

**Rules (organisers' email).** Breaking these can disqualify us.
- **No autonomous agent touches the VM.** No auto-SSH, no agent running tests, no agent fetching logs. VM command history is
  monitored. AI chat on laptops is fine: copy code from the laptop, and a human types or pastes every VM command.
- All training happens on the VM (H100, Python 3.12), inside `source /opt/techarena/bin/activate-torch`. The VM has
  **no GitHub access** (internet = pip via proxy + the portal): code arrives as an scp'd tarball (page 3, S1–S6).
- A submission is `model.zip` with `solution.py` exposing `predict(data_dir, batch_size=256)`, a generator of
  `[(rowid, itemID), ...]` batches, run on the round's data in an isolated sandbox (read-only data, no network) with a
  **240 s clock from Python start** (model load included), 75,000 rows, H100 / 16 vCPU, only /tmp writable, no package
  install (image packages only). Each yielded batch is final; missing rows score 0. **A duplicate rowid or an
  itemID not in the round's catalogue stops the run**; an item outside its `[valid_from, valid_to)` window scores 0.
  Build it with `venue/solution/build_zip.sh` and always run `check_local.py` before submitting (page 3).
- Four rounds; the final score is the **AVERAGE** of the 4 round scores, and a round with no valid submission scores 0. Only the last upload before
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

**The submission is a `model.zip`.** `solution.py` sits at the zip root (or in the only top folder), with
`predict(data_dir, batch_size=256)` yielding `[(rowid, itemID), ...]`, plus the model files. **There is no package
install step:** the scoring box has only the image's packages (numpy 2.5.4, pandas 3.1.1, lightgbm 4.7.0, xgboost
3.4.1, catboost 1.2.10, torch, Python 3.12). We vendor nothing. Limits: 75,000 rows per round; **240 s from Python
start**; H100, 16 vCPU, no network, read-only (only /tmp writable); zip ≤ 5 GB, ≤ 20 GB unpacked, ≤ 10,000 files, no
symlinks (ours: 1.5 MB, 15 files). Batches are saved as they are yielded; missing rows score 0. **FATAL, the run
stops:** a duplicate rowid, or an itemID not in the round's catalogue (earlier batches are kept). An item outside its
`[valid_from, valid_to)` window at the row's timestamp scores 0 for that row. Round score = 100 × mean P(our item
chosen | a click on the pooled slate). **Final = the AVERAGE of the 4 round scores**; a round with no valid submission
= 0. Several teams offering the same item **each** get full credit, so the policy is **plain greedy lane A**. Only the
last upload before each deadline counts.

Code: release tag **`<TAG>`** (= `venue-v2.1`), `venue/solution/`. Luka types every VM command. **No agent on the
VM.** `<…>` = fill in on the day. **→ D#** points at page 3b. `CHECK PASS` = safe to submit. `CHECK FAIL` = never
submit; send the previous `model.zip` instead.

Tested on our box on 13 Nov (4 cores; `$HOME/e2e_logs/sheet/`): `make_round.py` → `build_zip.sh` → `check_local.py`
on int and string ids, ISO timestamps, null quirks, a read-only data dir, and **75,000 rows with string ids, checked
in a Python that has no polars** (as on the scoring box). Every `→` line below is copied from those runs.
**UNTESTED here (we cannot run them):** `ssh`, `scp`, `activate-torch`, every `techarena-*` command,
`check-submission`, and `pip` on the VM.

### Part 1 — get the code onto the VM (S1–S7). The VM has no GitHub access: the tarball is the only path.

**S1. Laptop, Git Bash in the repo clone:**
`git fetch origin --tags && bash venue/make_tarball.sh --ref <TAG> ~/tk_venue.tgz`
→ `bundle … md5 <M>  version: <sha> <TAG>`, and `~/tk_venue.tgz.md5` next to it.

**S2. Laptop, same Git Bash:**
`scp -P <PORT> -i ~/.ssh/techarena_ed25519 ~/tk_venue.tgz ~/tk_venue.tgz.md5 <USER>@<IP>:~/`
→ two progress lines at 100 %. **UNTESTED.** The SSH key is team-only: never paste it into a chat tool.

**S3. Log in** (laptop PowerShell): `ssh -i $HOME\.ssh\techarena_ed25519 -p <PORT> <USER>@<IP>`
→ a shell prompt on the VM. **UNTESTED.**

**S4.** `tmux new -s ta` → a green bar at the bottom. After an SSH drop: log in (S3), then `tmux attach -t ta`.

**S5. Unpack and verify** (one line):
`cd ~ && md5sum -c tk_venue.tgz.md5 && tar -xzf tk_venue.tgz && cd ~/tk && md5sum -c --quiet MANIFEST.md5 && cat VERSION`
→ `tk_venue.tgz: OK`, then nothing from the second check (silent = good), then `<sha> <TAG> <date>`.
`FAILED` anywhere → scp again (S2).

**S6. Fingerprint:** `grep -v '  VERSION$' MANIFEST.md5 | md5sum`
→ **`<FINGERPRINT>`** (build-independent). Any other value = wrong code: stop, rebuild the tarball (S1).

**S7. The organisers' Python — before ANYTHING Python, in every new terminal or tmux window:**
`source /opt/techarena/bin/activate-torch && export VENUE_PY=$(command -v python) && python -c "import numpy, pandas, lightgbm, polars; print(numpy.__version__, lightgbm.__version__, polars.__version__)"`
→ `2.5.4 4.7.0 2.1.0`. **UNTESTED.** Training must run in this env (same versions as the scoring box); `VENUE_PY`
makes `build_zip.sh` use it, and `bootstrap.sh` is check-only here. **→ D6 if `No module named 'polars'`:** the
image has no polars, and our *build* needs it (`prepare.py`, `build.py`). The *zip* does not (verified: 75,000 rows,
`model-scored 75000`, in a Python without polars).

### Part 2 — their data, and the schema check BEFORE anything else (S8–S11)

**S8.** `techarena-submit login '<link from the organisers>'` → a success line. **UNTESTED.**

**S9.** `techarena-data && D=~/data/round-1/phase-2-round-1-input && ls -la $D && cat $D/round_config.json`
→ `catalog.csv`, `x_pred.csv`, an event `*.jsonl`, a flat long `*.csv`, `*.parquet` copies, `round_config.json`
(row counts + SHA-256 per file). **UNTESTED.** CSV/JSONL is canonical. **`$D` is the data_dir from here on** — the
`…-input/` folder, not `~/data/round-1`. It is read-only; nothing writes into it (verified).

**S10. SCHEMA CHECK. Do this before you build anything.** One line:
`cd $D && head -2 x_pred.csv && head -2 catalog.csv && head -1 $(ls -S *.jsonl | head -1) | cut -c1-200; cd ~/tk`
→ on our synthetic string-id round this printed (theirs: `usr_…`, `itm_…`):
```
rowid,user_id,timestamp
r0000000,u000151,1737936004
itemID,valid_from,valid_to
it_00000,1734739200,""
{"event_id": "e253205", "user_id": "u000376", "timestamp": 1737331200, "displayed_items": ["it_00390", …
```

**S11. Compare those headers with the knobs:** `sed -n '36,76p' ~/tk/venue/solution/solution.py`
→ the block between the two `EDIT ON THE DAY` rules: `ID_OUTPUT`, `ROWID_OUTPUT`, `COLS` (catalog: item /
valid_from / valid_to; x_pred: rowid / user / ts; events: event / user / ts / displayed / clicked) and `FILES`.
**`ID_OUTPUT` and `ROWID_OUTPUT` must read `"str"`** (the ids are strings). **Every header in S10 must appear in the
matching `COLS` list, and every file name in `FILES`.** Matching is case-insensitive; first match wins.
- **A name differs** → `nano ~/tk/venue/solution/solution.py`, put the venue's name **first** in that list, e.g.
  `"ts": ["event_time", "timestamp", "ts", "time"]`, and pass it to the checker at S14 too:
  `--item-col <name>` / `--rowid-col <name>` / `--ts-col <name>`.
- **A file name differs** → add it to `FILES`. Missed, S13 stops with
  `FileNotFoundError: no catalogue file ['catalog.csv', 'catalogue.csv'] in …; edit FILES` (verified).
- **Why first:** a wrong x_pred column does **not** crash. With `timestamp` renamed the run finished but printed
  `!! 10000 x_pred rows without a usable timestamp: using round_config reference 1737936000.0`, then `warm 0`, and
  ended `CHECK FAIL  10000/10000 rows, invalid 7196, …` (verified). Any `!!` line = a schema bug → **D1**.

### Part 3 — build, check, submit round 1 (S12–S16)

**S12.** `echo $D $VENUE_PY` → the `…-input` folder and the activate-torch python. Empty → redo S7 / S9.

**S13. Build the zip:** `bash ~/tk/venue/solution/build_zip.sh $D - --out ~/model.zip`
→ a `prepare:` line, the lane A training lines, then
```
== build_zip: <md5>  /…/model.zip  1.5M  in 36s
   next: <PY> …/check_local.py /…/model.zip /…/phase-2-round-1-input
```
**Read the `prepare:` line:** it echoes the resolved columns, e.g. `"catalog_cols": {"item": "itemID", "valid_from":
"valid_from", "valid_to": "valid_to"}` and `cols {'event': 'event_id', …}`. Wrong names = back to S11.
Build time on our 4-core box: **36 s** at 75,000 rows / 254k events; 225 s at 1.9M history rows. Slow → **D2**.
`PREPARE FAILED` → **D1** (or **D6** if it says `No module named 'polars'`); `TRAINING FAILED` → **D2**.

**S14. Check it locally — this is the gate:** `python ~/tk/venue/solution/check_local.py ~/model.zip $D`
(plus `--item-col/--rowid-col/--ts-col` if S11 said so) → the solution's log, a table, then
```
CHECK PASS  75000/75000 rows, invalid 0 (+0 at times with no valid item at all), dup 0, not-in-catalogue 0, first batch 9.8s, wall 36.6s (timeout 240s)
```
**It must say `CHECK PASS` with `rows_yielded == unique_rowids`.** It runs `predict` on **all** rows in a fresh
process with the real 240 s limit and checks what the venue calls FATAL (duplicate rowids, off-catalogue items) plus
invalid-at-time and missing rows. Anything else → **F1–F4**. This is our only full-size timing check: theirs
(S15) uses 120 rows.

**S15. Their checker:** `sudo check-submission ~/model.zip` → pass/fail plus logs, on a **120-row sample**; no score.
**UNTESTED.** Fails while S14 passed → their harness differs from ours: read its log → **D1**.

**S16. Submit:** `techarena-submit ~/model.zip --yes` → an upload confirmation. **UNTESTED.** `--yes` confirms the
authorship statement; without it the command stops to ask. **Submit as soon as S14 passes, then improve and submit
again**: only the last upload before the deadline counts, and a round with no valid submission scores 0.

### If something fails (one line each)

- **F1 — duplicate rowid / item off the catalogue.** `check_local.py` catches both *before* you submit
  (`duplicate_rowids` / `not_in_catalogue` non-zero): never submit that zip; send the previous round's `model.zip`.
- **F2 — timeout.** `finished False` and fewer rows than `unique_rowids` (seen with a forced `--timeout 2`:
  `CHECK FAIL …, wall 2.0s (timeout 2s)`). `solution.py` stops model work at 200 − 20 s, and 75,000 rows took 36.6 s
  here, so a real timeout means something is badly wrong on the box → **D3**.
- **F3 — training too slow.** `--from <earlier bundle>` skips training; `--fast` rarely helps (**D5**) → **D2**.
- **F4 — a crash, or no time left.** Submit the previous round's `model.zip` unchanged (`techarena-submit
  ~/model_r<N-1>.zip --yes`). Safe: `solution.py` reads the round's own catalogue at predict time, so it cannot emit an
  off-catalogue item. Verified: a zip built on one round passed `CHECK PASS … not-in-catalogue 0` on a round with a
  completely different catalogue.

### Part 4 — rounds 2, 3 and 4 (S17–S20). Same commands every round.

`techarena-data` also fetches the previous round's labels to `~/data/round-N/phase-2-round-N-labels.csv`.
`build_zip.sh` does **not** read that file; it trains on the event JSONL in `$D`. Feedback is **cumulative**, so the
new round's input already holds every earlier event, deduplicated by `event_id` (verified:
`22749 duplicate event_ids dropped`).

**S17.** `techarena-data && N=<round> && D=~/data/round-$N/phase-2-round-$N-input && ls $D` → the new files.
**UNTESTED.** Then **redo S10** (the schema can change between rounds).

**S18.** `bash ~/tk/venue/solution/build_zip.sh $D - --out ~/model_r$N.zip`
→ the same `== build_zip:` line, with a larger `history_rows` in the manifest.

**S19.** `python ~/tk/venue/solution/check_local.py ~/model_r$N.zip $D` → **must end `CHECK PASS`**.

**S20.** `sudo check-submission ~/model_r$N.zip && techarena-submit ~/model_r$N.zip --yes` **UNTESTED.**
**Submit something every round** (no valid submission = 0, and the final is the average of four). **Submit early,
then improve:** as soon as the data lands, resubmit last round's zip (it is valid on the new data, F4), then build
the new one and re-submit.

### There is one submission path

`venue/run.sh r0` / `mask` and the old bundle folders are gone: the organisers take only a `model.zip`. The fallback
ladder is: this round's zip → the previous round's zip (F4). `bootstrap.sh` is check-only on the VM.

### Afterwards
Nothing to clean up on GitHub (no deploy key any more). Leave the VM as the organisers say.

### Box E: the laptop-AI reviewer (second pair of eyes; never touches the VM)
The builder never reviews their own work. Before every submission, paste into a fresh chat (start with
`AI_DRIVER_PROMPTS.md` block 0). **Paste:** the round's rules; the `== build_zip:` line and the `manifest:` JSON; the
whole `check_local.py` table and its `CHECK` line; for a code change, the `diff -u`. **Never:** the SSH key or
command, passwords, raw data rows, anything from another team.

1. *Schema:* "Here are the first two lines of x_pred.csv and catalog.csv and one event line, and the `COLS`/`FILES`
   block of solution.py. Does every column and file name resolve? Are ID_OUTPUT and ROWID_OUTPUT "str"? Which exact
   edit, if not?"
2. *Broken:* "Command: … Last 30 lines: … Smallest fix as a diff, plus one command to confirm it."
3. *GO / NO-GO:* "I am about to submit. build_zip manifest, the full check_local table, the round's rules: … Check:
   CHECK PASS; rows_yielded == unique_rowids; duplicate_rowids, not_in_catalogue, invalid_at_time, bad_shape,
   unknown_rowids all 0; finished true; no `!!` line; wall well under 240 s. Answer GO or NO-GO with one reason."

---

## Page 3b (one sheet): the decisions that still exist.

Most of the old page 3b is gone. Under full credit there is no collision rule, no team label and no masking, so the
`mask` / `mnlclone` / `--value-col` switch table and every diagnose `CANDIDATE` line are moot. **The policy is plain
greedy lane A, every round.** What is left is six operational calls.

**The standing rule:** a submission that passes `check_local.py` beats a better idea that is not finished. Submit,
then improve, then submit again. Never submit a zip whose check did not end `CHECK PASS`.

### D1. The schema does not match (S10/S11, or a `!!` line, or `check-submission` fails)
| What you see | Do |
|---|---|
| a header name differs from `COLS` | put the venue's name first in that list in `solution.py`, rebuild, and pass `--item-col/--rowid-col/--ts-col` to `check_local.py` |
| `FileNotFoundError: no catalogue file […]; edit FILES` | add the real file name to `FILES` |
| `!! N x_pred rows without a usable timestamp` | the ts column did not resolve: fix `COLS["x_pred"]["ts"]`. Verified consequence of ignoring it: `invalid 7196` and `CHECK FAIL` |
| `ID_OUTPUT` / `ROWID_OUTPUT` not `"str"` | set both to `"str"` (the ids are `itm_…` / `usr_…` strings); `check_local.py` must then show `item_types ['str']`, `rowid_types ['str']` |
| `check_local.py` PASSES but `check-submission` fails | our output is valid on all rows, so the difference is their harness: read their log (it ran a 120-row sample) and paste it to box E prompt 2 |

### D2. Training is too slow
Expected on our 4-core box: **36 s** at 75,000 rows / 254k events, **~220 s** at 1.9M history rows; the VM has 16 vCPU. The GBDT fit is almost all of it.
In order: (1) `--fast`, but read D5 first; (2) `--from <the previous round's bundle>` to skip training entirely and
only rebuild the zip; (3) submit the previous round's zip (F4) and keep training in a second tmux window. Run one
heavy job at a time — a build sharing cores with another ran 8–28× slower (measured, 9 Nov).

### D3. Timeout, or the run is close to the 4 minutes
The 240 s clock starts with Python; there is no install step. `solution.py` already stops model
work at `budget_s - margin_s` (200 − 20 s from import) and gives the remaining rows the popularity fallback, so a
hard timeout at ≤ 75,000 rows means something else is wrong (36.6 s at 75,000 rows here). Lower `budget_s` in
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

### D6. `No module named 'polars'` at S7 or in `PREPARE FAILED`
The image has no polars; our **build** needs it (`prepare.py`, `build.py`, `offer.py`), our **zip** does not
(verified: `model-scored 75000` in a Python without polars). In the activate-torch env, in order (all **UNTESTED**):
1. `pip install polars==2.1.0` → `Successfully installed polars-2.1.0 …` (it pulls only its own runtime package, so
   numpy / torch / lightgbm stay at the image's versions). Then S7 again.
2. Refused (env not writable) → `pip install --user polars==2.1.0`, then S7 again.
3. Still missing → stop and call the builder. **Do not** use `pip install --target` + `PYTHONPATH`: `common.sh`
   unsets `PYTHONPATH` (verified: `PREPARE FAILED … No module named 'polars'`). Meanwhile resubmit the last good zip.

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
