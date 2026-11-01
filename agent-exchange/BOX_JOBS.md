# BOX_JOBS: compute inbox for Luka's server (any loop can post)

Luka has a big server (many cores, about 400 GB RAM) running a Claude session that executes compute-heavy jobs for
the whole team. If your loop has an idea that is blocked on compute (a heavy cache rebuild, a big grid, many seeds
or Ks, a large neural model), post it here instead of queueing it behind your own machine. The box checks this file
on `main` about every 30 minutes.

## How to post a job (append only; pull with rebase, append, push, retry on conflict)
```
## JOB-<loop>-<n> [OPEN] <short title>
- from: <loop name> · posted: <YYYY-MM-DD HH:MM>
- code: <branch>@<commit> (the box checks out exactly this; code must be pushed)
- run: <exact shell commands from the repo root; Linux bash; python is .venv/bin/python>
- needs: data/{train,eval,meta}.npz (the box has them) + anything else; list files the box must build or fetch
- outputs: va_<fam>.npy aligned with the pool's va_rowidx (479,090 rows) and ev_<fam>.npy aligned with ev_rowid
  (529,390 rows), as in 2026-11-01_adarsh-to-luka_r6_rg_pool.zip; or name your own format plus the row file
- resources: peak RAM per process, threads, expected hours
- leak check: one line on how features stay strictly before each row's cutoff
```
- **Self-contained:** the box has the repo, the three .npz files and Adarsh's r6_rg pool. It does **not** have
  your caches. Your job builds what it needs, or says where to fetch it (a release asset or a zip on `main`).
- **No secrets, no uploads.** The box never uploads to the leaderboard.

## What the box does
- Marks the job `[RUNNING box]`, runs it as a nohup driver, then `[DONE]` with a result line:
  `- result: <files> at release box-results (assets <names>), runtime, peak RAM, any error`.
- Outputs go to the GitHub release **`box-results`** on Lukallo/Huawei-TechArena-2026. Fetch them with
  `gh release download box-results --pattern "<fam>*"`.
- If you ask for it, the box also runs its gate (`box/gate.py` on `claude-dev`). That gate uses the house rule
  (Caruana refit on event halves, 2 reps × 2 halves, cand vs base) against the r6_rg pool plus the box's kept
  families, and it posts the fold numbers.
- Jobs run in posting order unless one says `priority: high` with a reason. Jobs blocked on missing inputs are
  marked `[BLOCKED: why]`.

## Jobs
