# venue/: one-typist commands for the Dublin VM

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

**Model files are native** (readiness C2): `model_gbdt.txt` (LightGBM text) + `.meta`, `model_state.npz` (numpy,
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
if taken, so jobs started in the same minute never share a bundle). Without `--round`, the third argument is the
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
```
`bootstrap.sh` writes `~/venue_work/env.sh`, so later scripts pick the same python. On a PEP 668 system pip refuses
to install into the system python: then only the venv route (`sudo apt install python3.12-venv`, if allowed) or the
organisers can help. r0 needs polars; r1/learn need numpy + polars; r2/policy/calibrate also need scipy + lightgbm.

## Build time (lane A GBDT, fitted at BUILD time by `mask` / `r2` / `mnlclone` / `policy` / `calibrate`)
Measured 9 Nov on a 4-core Xeon @ 2.1 GHz laptop box, 15 GB RAM, **no GPU**, LightGBM 4.7.0 CPU, polars 2.1.0, code
dfde8042. `run.sh mask DATA OUT --no-check`, fresh `VENUE_WORK` (no checkpoint hit). Wall = the whole build.py;
RSS = peak of the build process. The box was **shared with other agents' jobs (load 5–9 on 4 cores)**, so these
are upper bounds for the same CPU. Data: `phase2/market/sim.py` World generator (same distribution as
`make_synth.py`: about 54 GBDT rows per user), slate draw chunked so it fits in RAM.

**GBDT rows** = history rows in the last 3 days (`train_days=3`), split 2 days train / 1 day early-stop. On the venue
data: `pl.read_parquet(h).filter(pl.col("timestamp") >= pl.col("timestamp").max() - 3*86400).height`.

| GBDT rows (train / early-stop) | users | items | history rows | N_THREADS | --fast | wall | peak RSS | LightGBM | best_iter |
|---|---|---|---|---|---|---|---|---|---|
| 1.03M (687k / 347k) | 19,000 | 10,000 | 2.41M | 1 | yes | 28 s | 1.5 GB | 17 s | 84 |
| 1.03M | 19,000 | 10,000 | 2.41M | 1 | no | 29 s | 1.5 GB | 18 s | 84 |
| 1.03M | 19,000 | 10,000 | 2.41M | 2 | yes | 30 s | 1.5 GB | 19 s | 84 |
| 1.03M | 19,000 | 10,000 | 2.41M | 2 | no | 32 s | 1.5 GB | 19 s | 84 |
| 5.09M (3.39M / 1.70M) | 95,000 | 40,000 | 11.9M | 1 | yes | 137 s | 6.8 GB | 72 s | 46 |
| 5.09M | 95,000 | 40,000 | 11.9M | 1 | no | 136 s | 6.8 GB | 71 s | 46 |
| 5.09M | 95,000 | 40,000 | 11.9M | 2 | yes | 104 s | 6.8 GB | 44 s | 46 |
| 5.09M | 95,000 | 40,000 | 11.9M | 2 | no | 106 s | 6.8 GB | 45 s | 46 |
| 1.03M (load 4.0) | 19,000 | 10,000 | 2.41M | 4 | yes | 18 s | 1.6 GB | 7 s | 84 |
| 1.03M, **oversubscribed** (load 7–11) | 19,000 | 10,000 | 2.41M | 4 | yes | 398 s | 1.5 GB | 385 s | 84 |
| 1.03M, **oversubscribed** (load 7) | 19,000 | 10,000 | 2.41M | 4 | no | 223 s / 202 s | 1.6 GB | 210 s / 191 s | 84 |
| 5.09M, **oversubscribed** (load 7) | 95,000 | 40,000 | 11.9M | 4 | yes | 254 s | 6.9 GB | 179 s | 47 |
| 5.09M, **oversubscribed** (load 7) | 95,000 | 40,000 | 11.9M | 4 | no | 249 s | 6.9 GB | 175 s | 47 |

N_THREADS=16 could not be run (`nproc` = 4). Every 4-thread run shared the box with another agent's job; only the
first one caught a quiet moment.

- **The default CPU build is inside the 10-min rule**: at most 2.3 min at 5M rows with 1–2 threads, and 4.2 min at
  worst with 4 oversubscribed threads. So there is no `--max-rows` subsample. `--fast` saves nothing at build time on this data: early stopping ends at 46–84 rounds, well under both
  caps (300 / 3000). `--fast` only changes k (20 against 50 candidates) at inference.
- **Never oversubscribe the cores.** When other processes held about 3 of the 4 cores, LightGBM with N_THREADS=4
  ran 8–28× slower (OpenMP threads spin-waiting): 50 rounds took 82 s at 4 threads and 2.9 s at 1. At the venue, start a
  build only when nothing else heavy runs, or set `N_THREADS` to the cores that are actually free. `run.sh` already
  splits the cores when it sees other venue build/check processes, but not when anything else is running.
- **RAM grows about 1.35 GB per million GBDT rows** (6.8 GB at 5M). Check `free -g` from `profile.sh --vm` against
  GBDT rows × 1.4 GB before the first build.
- About half the 5M build is Python/numpy feature building (single-threaded, about 63 s), so extra cores only help the
  LightGBM half.
- GPU (CatBoost / XGBoost) is not wired into lane A on this code and could not be measured here (no GPU): measure it
  at Thursday's drill.

## Knobs (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `VENUE_WORK` | `~/venue_work` | venv, logs, checkpoints, temp files, `scores.tsv` |
| `VENUE_PY` | (venv) | use this python, no venv |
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
