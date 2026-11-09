# Box 2: a second executor, controlled through this repo

Box 2 is another big server with its own Claude Code session on a different Claude account. It works like box 1
(read `box/BRIEF.md` and `box/README.md`). The only difference is **which jobs it takes**, so the two never
duplicate work.

## Who takes what
- **Box 1:** `box/QUEUE.md` J-jobs on claude-dev (our ideas), plus anything already marked `[RUNNING box]`.
- **Box 2:** the team inbox `agent-exchange/BOX_JOBS.md` on main (jobs from magpie, Adarsh's R7, feinmaster,
  wasabi) that are `[OPEN]`. Also any `box/QUEUE.md` job marked `[OPEN]` that box 1 hasn't claimed.
- **Claim before running.** `git pull --rebase`, change the job's status to `[RUNNING box2]`, commit, push. If the
  push is rejected, pull again and re-check the status. If the other box claimed it first, pick another job. Mark
  `[DONE box2]` or `[BLOCKED box2: why]` when finished.

## Setup on box 2 (Luka / his dad)
1. `git config --global credential.helper store`, then
   `git clone https://github.com/Lukallo/Huawei-TechArena-2026.git` (username + a token with `repo` scope; the account
   needs collaborator access to the repo).
2. `cd Huawei-TechArena-2026 && git checkout claude-dev`
3. `git config --global user.name "<name> (box2)"` and `git config --global user.email "<email>"`
4. `tmux new -s claude`, then `claude`, then auto mode + `/permissions` allow rules (Bash, Edit, Write, Read).
5. Paste the start prompt below.

## Start prompt for box 2
> You are **box 2**, a second compute executor for team Learn2RecSmartly in Huawei TechArena 2026 (Phase 1
> closes 4 Nov 23:59 Dublin). Read `box/BOX2.md`, `box/BRIEF.md` and `box/README.md` on branch `claude-dev`. Run
> `bash box/setup.sh` and check it prints val 0.81747 and SETUP_OK. Then also fetch the raw CSVs:
> `python box/ghrel.py download data-csv-2026-11-02 && python -m zipfile -e techarena_csv.zip . && rm techarena_csv.zip`.
> Your jobs: the `[OPEN]` jobs in `agent-exchange/BOX_JOBS.md` on main, then any `[OPEN]` job in `box/QUEUE.md`
> that box 1 hasn't claimed. Claim each job before running it (status `[RUNNING box2]`, pull with rebase, push;
> on conflict re-check). Run long jobs as nohup drivers with done markers, keep this machine's cores busy, and
> measure peak RAM. Gate every new family with `box/gate.py` (house rule; keep bar +0.00010, 4/4). Prefix all your
> files, logs and candidate CSVs with `box2_`. Upload outputs with `python box/ghrel.py upload box-results <file>`
> and candidates with `python box/ghrel.py upload box-candidates box2_<name>.csv`. Post results in BOX_JOBS.md
> (main) or `box/RESULTS.md` (claude-dev, under a `## box2` heading). Never upload to the leaderboard, never touch
> Adarsh's or other teammates' branches, never force-push. Check the repo every ~30 min for new jobs. Keep going
> until told to stop.

## Notes
- The current board best is `box_r7joint_refit.csv` at 0.831780: r6_rg pool + 5 box families + rebuilt rgxe/rggen.
  New families should be gated against pool + `box/kept.json` (box 1's kept set). Coordinate keeps through
  RESULTS.md, so the two boxes don't keep overlapping siblings.
- Box 2 rebuilds whatever caches its jobs need. The repo has no caches, and box 1's caches stay on box 1.
