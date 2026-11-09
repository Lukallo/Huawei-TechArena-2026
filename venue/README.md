# venue/: one-typist commands for the Dublin VM

Plain bash + small python. No AI calls, no loops that decide anything, no network except `git clone` / `pip`.
Luka types every command. Every script prints its own timings and a clear verdict line.

| Script | Does | Verdict line |
|---|---|---|
| `bootstrap.sh` | venv (`--system-site-packages`, uses the VM's torch), installs missing packages one by one (wheelhouse first, then PyPI if it answers), prints a table | `READY` / `NOT READY` |
| `profile.sh DATA` | `python -m toolkit.load DATA`, saved to `~/venue_work/logs/profile.txt` | exit code |
| `run.sh RUNG DATA OUT [--limit S] [--fast] [--detach]` | builds a self-contained submission folder `OUT`, then runs `check.sh` on it | `CHECK PASS/WARN/FAIL` |
| `check.sh SUB [--limit S]` | format + timed dry run of a COPY of `SUB` in a fresh process; import-time report | `CHECK PASS/WARN/FAIL` |
| `test_e2e.sh [DIR]` | the whole workflow on synthetic data from a fresh clone | `E2E PASS/FAIL` + table |
| `make_tarball.sh [OUT.tgz]` | Plan B code tarball (committed code only, no data) | md5 + size |

`DATA` = a folder with `history.parquet` in the market format (`event_id, user_id, item_id, timestamp, clicked`), and
optionally `catalogue.parquet` and `dev_requests.jsonl`; a market folder (`mk/`, with `public/`) works too.
**The venue data format is unknown until Saturday:** the first job of round 1 is an adapter from it to this format
(see `phase2/INTERFACE.md`). Everything below assumes that adapter wrote `~/data/` (`DATA=~/data`).

Work files (venv, logs, checkpoints, temp) live in `~/venue_work` (`VENUE_WORK=...` to move it). Never in /tmp.

## Rungs (`toolkit/SCENARIOS.md` §1). Always ship the highest rung that passes `check.sh`
| Rung | What | Train on VM | Inference (synthetic, 300 req) |
|---|---|---|---|
| `r0` | popularity, last 2 days (pop.json fallback); polars only | 0 s | 0.2 s |
| `r0lite` | popularity with the Python standard library only (Plan C) | 0 s | < 0.1 s |
| `r1` | `phase2/market/agents/compete` (co-click/CTR conditional logit + MNL rival-aware choice); `--fast` = `baseline` (last click, else popular) | 0 s (fits at run time) | 1.5 s |
| `r2` | lane A GBDT offer scorer (`phase2/offer`), trained at build time, `model.pkl` shipped; `--fast`: k=20, ≤300 trees | ~4 s on 370k rows | 0.8 s |
| `r3`, `r4` | **NOT READY**: print a banner and build `r2` (BUILD.json says `requested r3, built r2`) | | |
| `policy` | r2 model + MNL expected-credit choice against heuristic rival offers | reuses r2 (checkpoint) | 0.8 s |
| `learn` | `phase2/market/agents/learner`: IPS bandit over offer rules, reads released feedback at run time | 0 s | 1.4 s |
| `calibrate` | r2 model + Platt/isotonic map fitted on released responses (2-fold CV picks the method) + MNL policy | < 1 s | 0.9 s |

Training checkpoint: `~/venue_work/ckpt/model_<history md5>-<md5 of data + training code>-fast<0|1>.pkl`. Re-running a
build on the same data and code skips training (any code change retrains); `policy` and `calibrate` reuse r2's model automatically (or say `--from SUB`).
Each submission holds `BUILD.json` (rung, data md5, git commit, timings, md5 of every file).

---

## 1. Setup slot (Sat 11:10–11:30, target < 10 min)
```bash
git clone https://github.com/Lukallo/Huawei-TechArena-2026.git tk && cd tk
bash venue/bootstrap.sh                        # must end READY
bash venue/profile.sh ~/data                   # read it: ids, time column, response column, sizes
```
If `bootstrap.sh` says NOT READY: go to Plan B at once (11:20 at the latest).

## 2. Every round (in tmux: `tmux new -s r1`; after an SSH drop: `tmux attach -t r1`)
Set the round's limit once: `L=60` (seconds, as announced; imports count).
```bash
bash venue/run.sh r0 ~/data ~/subs/r0 --limit $L          # safety net: SUBMIT THIS FIRST
bash venue/run.sh r2 ~/data ~/subs/r2 --limit $L          # default core
bash venue/run.sh policy ~/data ~/subs/pol --limit $L     # competition-aware choice on the r2 model
```
Submit the folder whose last line says `CHECK PASS`. `CHECK WARN` = it finished but used > 50% of the limit, or some
users got no offer: use `--fast` or the rung below. `CHECK FAIL` = never submit it.

Re-check any folder (e.g. after copying it): `bash venue/check.sh ~/subs/r2 --limit $L`

Long training that must survive an SSH drop or lunch:
```bash
bash venue/run.sh r2 ~/data ~/subs/r2 --limit $L --detach     # prints attach / tail / status commands
```
It prints the exact commands (names are `run_<out name>_<hash>.log/.status`, tmux session `venue_<out name>_<hash>`):
`tail -f ...log` (Ctrl-C stops only the tail), `cat ...status` (RUNNING / DONE exit=0 / FAILED exit=N).
- **Same command again while it runs:** prints the same three commands and leaves the job alone.
- **After it died** (crash, reboot): the same command starts it again; finished training is reused from the checkpoint.
- **To kill it and start over:** add `--restart`.

## 3. After responses are released (round 2+)
`FB` = the released responses (parquet file, glob or folder), `RQ` = the requests of those rounds (requests.jsonl, or a
folder searched recursively).
```bash
bash venue/run.sh calibrate ~/data ~/subs/cal --limit $L --feedback FB --requests RQ
bash venue/run.sh learn ~/data ~/subs/learn --limit $L       # needs the feedback passed at run time by the harness
```
`calibrate` prints `cv_logloss` for raw / platt / isotonic and the ECE: ship it only if the CV log loss beats raw.

## 4. Before each deadline (freeze 30 min before)
```bash
bash venue/check.sh ~/subs/FINAL --limit $L                   # the exact folder you will submit: CHECK PASS
cat ~/subs/FINAL/BUILD.json | head -20                        # rung, data md5, commit
```

---

## Plan B: no git on the VM, or bootstrap cannot reach PyPI
On the laptop (before Saturday, and again after the last merge):
```bash
bash venue/make_tarball.sh ~/tk_venue.tgz                     # committed code only, ~1 MB; prints md5
scp ~/tk_venue.tgz USER@VM:~ && scp -r ~/work/nesto/huawei/wheelhouse USER@VM:~/wheelhouse   # 1.5 GB, 50 wheels
```
On the VM:
```bash
tar -xzf tk_venue.tgz && cd tk && md5sum ~/tk_venue.tgz       # compare with the laptop's md5
bash venue/bootstrap.sh                                       # finds ~/wheelhouse, installs offline, pinned
```
The wheelhouse is for Python 3.12 manylinux; pins come from `toolkit/requirements-venue.txt`.

## Plan C: no venv possible, pip blocked (stock Ubuntu 24.04: PEP 668 "externally-managed"), no polars
**First, a valid submission with the standard library only** (python3, nothing else):
```bash
VENUE_PY=$(command -v python3) bash venue/run.sh r0lite ~/data ~/subs/r0lite --limit $L   # build + check, stdlib only
```
`r0lite` counts item popularity from any `*.csv`/`*.tsv` with an `item_id`-like column (only rows with `clicked`=1
if that column exists) and from the histories in `*.jsonl` request files; parquet needs packages, so it is skipped.
At run time the agent first writes that item for everyone, then the most frequent recent item in the requests'
own histories. Its check (`venue/r0_stdlib.py check`) runs it in a fresh process under the limit, like check.sh.

Then try to get packages:
```bash
VENUE_PY=$(command -v python3) bash venue/bootstrap.sh        # use the system python directly; every script follows
```
`bootstrap.sh` writes `~/venue_work/env.sh`, so later scripts pick the same python. On a PEP 668 system pip refuses
to install into the system python: then only the venv route (`sudo apt install python3.12-venv`, if allowed) or the
organisers can help. r0 needs polars; r1/learn need numpy + polars; r2/policy/calibrate also need scipy + lightgbm.
Ship the highest rung whose packages import. Ask the organisers once for the missing package, don't wait.

## Knobs (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `VENUE_WORK` | `~/venue_work` | venv, logs, checkpoints, temp files |
| `VENUE_PY` | (venv) | use this python, no venv |
| `VENUE_WHEELHOUSE` | `./wheelhouse`, `~/wheelhouse`, `$VENUE_WORK/wheelhouse` | offline wheels |
| `VENUE_OFFLINE` | 0 | 1 = check only: install nothing (neither wheelhouse nor PyPI) |
| `VENUE_PIP_TIMEOUT` | 300 | seconds per pip call for a required package |
| `VENUE_OPT_BUDGET` | 120 | seconds in total for all optional packages |
| `N_THREADS` | all cores | LightGBM / BLAS threads |

## Testing (laptop / box, not the VM)
```bash
VENUE_PY=~/venv/bin/python N_THREADS=2 bash venue/test_e2e.sh ~/venue_e2e
```
Builds every rung on `make_synth.py --users 3000 --items 2000` data, checks each, runs market rounds 1–3
(r2, calibrate on round-1 responses, learn), a `--detach` build, a must-fail gate check, and an r0 from the
unpacked Plan B tarball. Must end `E2E PASS`.

## Known gaps
- r3 (SASRec feature) and r4 (MNL slatenet blend) are placeholders that build r2.
- The adapter from the venue data format to `history.parquet` is written on site.
- `policy`/`calibrate` use heuristic rival rates (offerlib.HEUR); estimating them from `release=all` feedback is not
  wired into the venue agent (the `learn` and `r1` agents do it).
- LightGBM trains on CPU (the PyPI wheel has no CUDA). CatBoost/XGBoost GPU are not wired into lane A.
