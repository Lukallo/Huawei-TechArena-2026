# venue/: one-typist commands for the Dublin VM

> **OBSOLETE FOR PHASE 2 SUBMISSIONS — use `toolkit/CHEATSHEET.md` page 3 and `venue/solution/`.** The organisers'
> format (13 Nov) is a `model.zip` with `solution.py` (`predict(data_dir, batch_size)`), built by
> `venue/solution/build_zip.sh` and checked by `venue/solution/check_local.py`. The `run.sh <rung>` / `check.sh` flow
> below builds an `agent.py` bundle with **no `solution.py`**, which the venue rejects as `invalid_submission`.
> `bootstrap.sh`, `common.sh`, `profile.sh` and `make_tarball.sh` are still used by page 3.

Plain bash + small python. No AI calls, no loops that decide anything, no network except `pip`. **No git and no token
ever on the VM** (readiness A6): code arrives as a tarball by scp and is verified by md5. Luka types every command.
Every script prints its own timings and a clear verdict line.

| Script | Where | Does | Verdict line |
|---|---|---|---|
| `make_tarball.sh [--ref TAG] [OUT.tgz]` | laptop | `git archive` of the tagged commit + `VERSION` + `MANIFEST.md5` inside; `OUT.tgz.md5` beside it | md5 + size |
| `profile.sh --vm` | VM | first-login checks: GPU, tmux, disk, RAM, cores, python, torch/CUDA, internet (`pip download`, 10 s), `/tmp` noexec, clock | table |
| `bootstrap.sh` | VM | venv (`--system-site-packages`, uses the VM's torch); missing packages one by one (wheelhouse first, then PyPI if it answers) | `READY` / `NOT READY` |
| `profile.sh DATA` | VM | `python -m toolkit.load DATA` | exit code |
| `run.sh RUNG DATA OUT [--round N] [--limit S] [--fast] [--detach]` | VM | builds a self-contained bundle, then `check.sh` | `CHECK PASS/WARN/FAIL` |
| `check.sh SUB [--limit S]` | VM | audit + `MANIFEST.md5` + isolated timed dry run + import costs + a `scores.tsv` line | `CHECK PASS/WARN/FAIL` |
| `test_e2e.sh [DIR]` | laptop/box | the whole Plan A workflow on synthetic data | `E2E PASS/FAIL` + table |

`DATA` = a folder with `history.parquet` in the market format (`event_id, user_id, item_id, timestamp, clicked`), and
optionally `catalogue.parquet` and `dev_requests.jsonl`; a market folder (`mk/`, with `public/`) works too.
**The venue data format is unknown until Saturday:** the first job of round 1 is an adapter from it to this format
(see `phase2/INTERFACE.md`). Everything below assumes that adapter wrote `~/data/` (`DATA=~/data`).

Work files (venv, logs, checkpoints, temp, `scores.tsv`) live in `~/venue_work` (`VENUE_WORK=...` to move it). Never /tmp.

## Rungs (`toolkit/SCENARIOS.md` §1). Always ship the highest rung that passes `check.sh`
| Rung | What | Train on VM | Inference (synthetic, 300 req) |
|---|---|---|---|
| `r0` | popularity, last 2 days (pop.json fallback); polars only | 0 s | 0.2 s |
| `r0lite` | popularity with the Python standard library only (Plan C) | 0 s | < 0.1 s |
| `r1` | `phase2/market/agents/compete` (co-click/CTR conditional logit + MNL rival-aware choice); `--fast` = `baseline` (last click, else popular) | 0 s (fits at run time) | 1.5 s |
| `r2` | lane A GBDT offer scorer (`phase2/offer`), trained at build time; **value-ordered anytime** (users whose fallback item the model rates lowest are upgraded first; a deadline cuts the least valuable users); `--fast`: k=20, ≤300 trees | ~4 s on 370k rows | 1.3 s |
| **`mask`** | **THE DEFAULT** (`laneA_mask`, market-v3 sweep, `phase2/market/ROUNDS.md` §C2): r2 model; lane A's best item after masking the items this user rejected or skipped from us, baked into the bundle at build time from `--feedback PATH[,PATH...]` (masked.npz; the agent needs no runtime input), plus any feedback file the harness passes at run time (union). `--value-col COL`: maximise value × p (items with values) | reuses r2 (checkpoint) | 1 s |
| `mnlclone` | switch rule (`laneA_mnlclone`): keep the best unless a likely clone of us makes the uncontested 2nd/3rd worth more under MNL expected credit. **Switch to it only** if release=all (or any sign of who won) shows rivals offering our best item to ≥ 90% of users (a twin); without clones it costs 0.015–0.03 | reuses r2 | 1 s |
| `r3`, `r4` | **NOT READY**: print a banner and build `r2` (BUILD.json says `requested r3, built r2`) | | |
| `policy` | r2 model + MNL expected-credit choice against heuristic rival offers | reuses r2 (checkpoint) | 1.3 s |
| `learn` | `phase2/market/agents/learner`: IPS bandit over offer rules, reads released feedback at run time | 0 s | 1.4 s |
| `calibrate` | r2 model + Platt/isotonic map fitted on released responses (2-fold CV picks the method) + MNL policy | < 1 s | 1.3 s |

**Model files are native** (readiness C2): `model_gbdt_<k>.txt` (LightGBM text; xgb `.json` / CatBoost `.cbm` if used), `model_state.npz` (numpy,
loaded with `allow_pickle=False`), `model_meta.json`. No pickles in a bundle (`check.sh` refuses them), all paths
relative to `agent.py`, and at inference an agent reads only its own folder plus the files the harness passes.
Training checkpoint (internal, never shipped): `~/venue_work/ckpt/model_<history md5>-<md5 of data + code>-fast<0|1>.pkl`;
the same data and code skip training, any code change retrains; `policy`/`calibrate` reuse it (or `--from SUB`).
Each bundle holds `BUILD.json` (rung, data md5, commit, timings, md5 per file) and, after `check.sh`, `MANIFEST.md5`.

---

## 0. Laptop, before Saturday (and after the last merge): build the bundle
```bash
bash venue/make_tarball.sh --ref venue-v1 ~/tk_venue.tgz      # tag set by Luka/Adarsh; prints md5 + the VM commands
scp ~/tk_venue.tgz ~/tk_venue.tgz.md5 USER@VM:~               # (separate terminal, no agent in it)
scp -r ~/work/nesto/huawei/wheelhouse USER@VM:~/wheelhouse    # 1.5 GB, 50 wheels: in the background, early
```
`git clone` is a laptop-only path (development and `test_e2e.sh`). Never clone on the VM.

## 1. Setup slot (Sat 11:10–11:30, target < 10 min). Plan A
```bash
md5sum -c tk_venue.tgz.md5                                    # tk_venue.tgz: OK
tar -xzf tk_venue.tgz && cd tk && md5sum -c --quiet MANIFEST.md5 && cat VERSION   # silent = every file OK
bash venue/profile.sh --vm                                    # GPU, tmux, disk, internet, clock (10:15 slot)
bash venue/bootstrap.sh                                       # must end READY (finds ~/wheelhouse by itself)
bash venue/profile.sh ~/data                                  # ids, time column, response column, sizes
```
If `bootstrap.sh` says NOT READY: Plan C at once (11:20 at the latest).

## 2. Every round (in tmux: `tmux new -s r1`; after an SSH drop: `tmux attach -t r1`)
Set the round number and limit once: `N=1; L=60` (seconds, as announced; imports count).
```bash
bash venue/run.sh r0 ~/data ~/subs --round $N --limit $L      # safety net: SUBMIT THIS FIRST
bash venue/run.sh mask ~/data ~/subs --round $N --limit $L    # THE DEFAULT (laneA_mask), round 1: no feedback yet
# round 2+: BAKE our released responses (all rounds so far) into the bundle; the venue may pass no feedback at run time
bash venue/run.sh mask ~/data ~/subs --round $N --limit $L --feedback ~/released --self OUR_LABEL
#   prints "mask: baked N pairs for M users from K of our rows (label OUR_LABEL)": K must be about our offers so far
#   OUR_LABEL = how the release names us in its agent column (the sim says "self"; maybe the team name). It REFUSES:
#   - no row with that label (lists the labels it found)      -> --self <the right one>
#   - no agent column                                         -> --own-only if the file holds ONLY our offers,
#                                                                 or --map THEIRNAME=agent if it is just renamed
#   - event words it does not know (lists them)               -> --map event:WORD=accept,event:OTHER=reject
#   parquet, csv and tsv are read; folders and comma-separated lists work.
# "WARN: mask == r2 (no feedback baked in)" in round 2+ = you forgot --feedback: rebuild
# twin rivals seen (switch rule above)?  bash venue/run.sh mnlclone ~/data ~/subs --round $N --limit $L
# items carry values?                   bash venue/run.sh mask ~/data ~/subs --round $N --limit $L --value-col value
cat ~/venue_work/scores.tsv                                   # one line per check: bundle, md5, rung, limit, result
```
With `--round N` each bundle is `~/subs/R{N}_{rung}_{commit}_{HHMM}` (UTC; the name is reserved atomically, `_2`
if taken, so jobs started in the same minute never share a bundle; the reservation is a hidden `.NAME.reserved`, and
the bundle folder itself appears only when its build is complete, so `ls -td ~/subs/R1_mask_*` never lists a bundle a
`--detach` build is still writing; `check.sh` refuses such a folder in one line). Without `--round`, the third argument is the
bundle folder itself. Two builds into the same folder: the second one refuses ("another build is writing ...").
Several builds at once split the cores automatically (with a warning) unless you set `N_THREADS`.
Submit the bundle whose last line says `CHECK PASS`. `CHECK WARN` = it finished but used > 50% of the limit, some
users got no offer, fewer than 90% of users got the model's offer (`model share`: the deadline cut the model), or the
network could not be isolated: use `--fast` or the rung below. `CHECK FAIL` = never.
Write the organisers' score into the `score` column of `scores.tsv` when it comes back.

What `check.sh` does (readiness A7, C1): lists every file with size and kind; **refuses** data files (.parquet .csv
.tsv .jsonl ...), pickles, symlinks, syntax errors and absolute paths in `agent.py`/configs; writes `MANIFEST.md5` into
the bundle (its md5 = the bundle md5); runs a copy with `env -i` (PATH, HOME, LANG only), `CUDA_VISIBLE_DEVICES=`
(CPU only), from another cwd, inputs copied to a scratch dir, **no network** (`unshare -n`, else `unshare -rn`, else a
WARN), SIGKILL at the limit, and an **audit hook** that FAILs the check if the agent opens or lists anything outside
its copy, its inputs, the python installation and /usr /proc /dev /etc /sys (e.g. the training data via a path built
at run time; subprocesses of the agent are not covered); then reports import costs and the model share.
Re-check any bundle: `bash venue/check.sh ~/subs/R1_mask_abc1234_1142 --limit $L` (`--n-req 50000` to time the real size).
A corrupt training checkpoint is detected, deleted and retrained automatically.

Long training that must survive an SSH drop or lunch:
```bash
bash venue/run.sh mask ~/data ~/subs --round $N --limit $L --detach   # prints attach / tail / status commands
```
- **Same command again while it runs:** prints the same three commands and leaves the job alone.
- **After it died** (crash, reboot): the same command starts it again; finished training is reused from the checkpoint.
- **To kill it and start over:** add `--restart`.

## 3. After responses are released (round 2+)
`FB` = the released responses (parquet file, glob or folder), `RQ` = the requests of those rounds (requests.jsonl, or a
folder searched recursively).
```bash
bash venue/run.sh calibrate ~/data ~/subs --round $N --limit $L --feedback FB --requests RQ
bash venue/run.sh learn ~/data ~/subs --round $N --limit $L   # reads the feedback the harness passes at run time
```
`calibrate` prints `cv_logloss` for raw / platt / isotonic and the ECE: ship it only if the CV log loss beats raw.

### Round diagnostic: which world are we in? (R1 ends 15:30, R2 starts 16:00: run this first)
```bash
bash venue/run.sh diagnose FB --model ~/subs/r2 --requests RQ --data ~/data     # < 60 s at 100k requests
```
`FB` = the released responses: our harness's `released/us/` folder, or the venue file(s) in parquet / csv / jsonl.
**Only columns named exactly as the canonical names are used** (`user_id item_id response` required;
`request_id round agent chosen_item reward position latency p segment value` optional); every other column needs
`--map their_col=canonical` (nothing is guessed: `score`, `rank`, `chosen` are ignored unless mapped). The COLUMNS
line at the top shows the final mapping. Ours = agent `self` or `--self NAME`. Needs numpy + polars; `--model` also
lightgbm + scipy. `--offers OURS.csv` with a `p` column replaces `--model` for our own rows. `--no-refit` skips the
lane A refit (it runs on <= 50k sampled rows).
One screen, numbered: 1 no-pick rate, 2 user model (informational), 3 position effect, 4 collision rate + rule
(split / first position / faster / nobody), 5 which model family predicts the simulator's picks (informational),
6 noise (pick-rate SE; a change between rounds is noise below 2.8 SE), and section 7, the advisory block printed
FIRST: `POLICY: mask (DEFAULT)`, `CANDIDATE ... (decide by hand)` lines, `WORLD:` and `why:`. Nothing switches
automatically. Full numbers: `$VENUE_WORK/logs/diagnose.json`.
**The diagnostic is ADVISORY** (decision #46, after review 5): the first line is always `POLICY: mask (DEFAULT)`
(laneA_mask, exploration 0 %), then its `do:`. Possible switches are `CANDIDATE ... (decide by hand)` lines, each
with its evidence, its own `do:` and CHECK lines that need OUTSIDE knowledge (rules sheet, data dictionary); then
WORLD and why, then the detailed sections. Candidates:
- `mnlclone`: collisions earn nobody anything (reward column, >= 95% of informative collisions, lower 95% >= 0.90,
  no response/reward disagreement), or ONE rival copies our item in the LATEST round (mean per-user share AND
  request rate over ALL our users / requests, both lower 95% >= 0.90).
- `r1 --fast` (never r0: pure popularity scored 0.06-0.10): the faster answer is credited on collisions (+ a
  correlational flip test) AND our collision rate >= 0.5 (clone-like). With bot rivals mask wins: market table
  C_U1_bots_fastest mask 0.407 / re-offer 0.404 / popularity 0.088; C_U2_bots_fastest 0.620 / 0.616 / 0.060;
  C_U1_clones_fastest 0.338 / re-offer 0.576 / 0.104.
- `mask --value-col value`: a `value` column >= 0, per item, >= 80% covered, not the reward; CHECK: the organisers'
  scoring rule says a pick earns the item's value (a play count passes every automatic test).
Blank responses are UNKNOWN (never 0): a collided group
with a blank, or responses that disagree with `chosen_item` on uncontested offers, make every collision rule '?'.
Unknown response words stop the run (declare them: `--pos-words listened --neg-words skipped`); a 1/2 coding is
refused. The user model and the best family never move the policy; '?' or '|' verdicts are uncertain by
construction. Collisions are invisible with own-only feedback, so those switches need release=all or the
organisers' answer. Every failure prints "→ KEEP the current policy (`mask`); paste this to the laptop AI."
The `do:` line is runnable as printed: absolute run.sh path, every argument quoted, the next round number, the
limit (pass `--limit S` to diagnose, else it prints `"$L"` and tells you to set L), `--data` / `--subs` as given,
the feedback path(s), `--self` / `--own-only` / `--map` when needed; check the mask build's "baked N pairs" line.
Every CANDIDATE prints 3 `CHECK [ ]` lines that need outside knowledge (the rules sheet, the data dictionary, what
the organisers said about rivals): tick them before you act; if one cannot be ticked, KEEP mask.
Third review rules: credit on collisions = reward > 0 when a reward column exists (a split tie can carry response 0,
reward 0.5); without a reward column 'nobody' cannot be proven ('?'). The twin rate is computed over ALL our users
and requests of the latest round. A 'rival' that offers our item on > 99% of
requests is us under another label (us/ + all/ folders): diagnose stops (`--rival-may-mirror` for a real exact twin).
Labels compare case- and space-insensitively. item_id < 0 / blank = no offer (dropped, never a collision). Request
ids are taken per round. Values must be >= 0 and known for >= 80% of offered items.
Via run.sh it runs with `--guard`: it reads only the paths on its command line (globs expanded first, hidden folders
skipped, symlinks out refused), the code it imports and Python itself; it writes only the `--json` file and
`--refit-out`, which it never reads. Our own report json is skipped when it lies among the responses.
Tests: `python venue/test_diagnose.py` (worlds U1-U4 x collision rules x mis-scaled predictors, adapter and guard
tests, 100k timing) and `python venue/test_adversarial.py` (100 review cases: POLICY always mask, the right candidates,
or a clear stop).

## 4. Before each deadline (freeze 30 min before)
```bash
bash venue/check.sh ~/subs/FINAL --limit $L                   # the exact bundle you will submit: CHECK PASS
head -20 ~/subs/FINAL/BUILD.json                              # rung, data md5, commit
```

---

## Plan B: the wheelhouse did not come over, or bootstrap cannot install
Copy the wheelhouse again (`scp -r ... ~/wheelhouse`, or from the USB stick) and re-run `bash venue/bootstrap.sh`
(idempotent: it installs only what is missing, one package at a time). `VENUE_WHEELHOUSE=/path` if it lives elsewhere.
The wheelhouse is for Python 3.12 manylinux; pins come from `toolkit/requirements-venue.txt`.

## Plan C: no venv possible, pip blocked (stock Ubuntu 24.04: PEP 668 "externally-managed"), no polars
**First, a valid submission with the standard library only** (python3, nothing else):
```bash
VENUE_PY=$(command -v python3) bash venue/run.sh r0lite ~/data ~/subs/r0lite --limit $L   # build + check, stdlib only
```
`r0lite` counts item popularity from any `*.csv`/`*.tsv` with an `item_id`-like column (only rows with `clicked`=1
if that column exists) and from the histories in `*.jsonl` request files; parquet needs packages, so it is skipped.
At run time the agent first writes that item for everyone, then the most frequent recent item in the requests'
own histories. Its check (`venue/r0_stdlib.py check`) runs it in a fresh process under the limit.

Then try to get packages:
```bash
VENUE_PY=$(command -v python3) bash venue/bootstrap.sh        # use the system python directly; every script follows
VENUE_PY=$(command -v python3) VENUE_INSTALL_INTO_PY=1 bash venue/bootstrap.sh   # ... and pip-install what is missing
```
An external `VENUE_PY` is CHECK-ONLY by default (bootstrap prints one line saying so): nothing is installed into it
unless `VENUE_INSTALL_INTO_PY=1` is set too.
`bootstrap.sh` writes `~/venue_work/env.sh`, so later scripts pick the same python. On a PEP 668 system pip refuses
to install into the system python: then only the venv route (`sudo apt install python3.12-venv`, if allowed) or the
organisers can help. r0 needs polars; r1/learn need numpy + polars; r2/policy/calibrate also need scipy + lightgbm.

## Knobs (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `VENUE_WORK` | `~/venue_work` | venv, logs, checkpoints, temp files, `scores.tsv` |
| `VENUE_PY` | (venv) | use this python, no venv; bootstrap only CHECKS it (installs nothing) |
| `VENUE_INSTALL_INTO_PY` | 0 | 1 = bootstrap may pip-install missing packages into `VENUE_PY` |
| `VENUE_WHEELHOUSE` | `./wheelhouse`, `~/wheelhouse`, `$VENUE_WORK/wheelhouse` | offline wheels |
| `VENUE_OFFLINE` | 0 | 1 = check only: install nothing (neither wheelhouse nor PyPI) |
| `VENUE_PIP_TIMEOUT` | 300 | seconds per pip call for a required package |
| `VENUE_OPT_BUDGET` | 120 | seconds in total for all optional packages |
| `N_THREADS` | all cores | LightGBM / BLAS threads |

## Testing (laptop / box, never the VM)
```bash
VENUE_PY=~/venv/bin/python N_THREADS=2 bash venue/test_e2e.sh ~/venue_e2e
```
Builds the bundle with `make_tarball.sh`, verifies and unpacks it (no `.git`), and from the unpacked copy runs
bootstrap, `profile.sh --vm`, every rung, isolated checks, the audit (must refuse a data file), `--round` naming +
`scores.tsv`, value-ordered anytime under a 6 s limit with 20000 requests, the detach semantics, the stdlib r0lite,
market rounds 1–4 (r2, calibrate on round-1 responses, learn, mnlclone, then mask as the counting re-run of round
4), a mask check with released feedback as input, `--value-col`, and the parity test against the market-v3 sweep
code (`venue/test_parity.py`: mask / mnlclone / value offers identical on ≥ 99% of requests; it runs when commit
6b5496a2 is reachable from the source checkout). Must end `E2E PASS`.

## Known gaps
- r3 (SASRec feature) and r4 (MNL slatenet blend) are placeholders that build r2.
- The adapter from the venue data format to `history.parquet` is written on site.
- `policy`/`calibrate` use heuristic rival rates (offerlib.HEUR); estimating them from `release=all` feedback is not
  wired into the venue agent (the `learn` and `r1` agents do it).
- The value order is a proxy (low model probability of the fallback item first); its gain over natural order under
  a binding deadline has not been measured.
- LightGBM trains on CPU (the PyPI wheel has no CUDA). CatBoost/XGBoost GPU are not wired into lane A, so no
  `.cbm`/xgb `.json` writer exists yet (check.sh already accepts those formats).
- `r1`/`learn` bundles have no `pop.json` first answer (they write last-click/popular as soon as the history is read).
