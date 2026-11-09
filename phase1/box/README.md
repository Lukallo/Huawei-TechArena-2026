# box/: the big-server Claude session's workspace

This folder holds everything the remote Claude on Luka's server needs. Only that session writes here.

| File | What |
|---|---|
| `BRIEF.md` | Situation, recipe, ideas, ownership and rules. Read first. |
| `ghrel.py` | GitHub release download/upload without gh (uses the token git saved). |
| `setup.sh` | One-time setup: venv, packages, data (release `data-npz-2026-11-01`), Adarsh's pool. Ends with `SETUP_OK`. |
| `gate.py` | Keep/drop gate against the r6_rg pool (0.830878) plus `kept.json`. It also writes candidate CSVs. |
| `kept.json` | Families kept so far, with weights. Written by `gate.py keep`. |
| `gate_log.tsv` | One line per gate run. Appended by `gate.py gate`. |
| `RESULTS.md` | The session's log: one section per idea (claim, numbers, verdict), plus candidate CSV lines at the top. |
| `drivers/` | nohup shell drivers for long jobs. `logs/` holds their output and is gitignored. |

## For Luka: starting the session
On the box, inside `tmux`, after `git config --global credential.helper store`:
```bash
git clone https://github.com/Lukallo/Huawei-TechArena-2026.git && cd Huawei-TechArena-2026 && git checkout claude-dev
claude
```
Then paste this prompt:

> You are the box session for team Learn2RecSmartly in Huawei TechArena 2026. Read `box/BRIEF.md` and `box/README.md`
> on branch `claude-dev`, then run `bash box/setup.sh` and confirm it prints val 0.81747 and SETUP_OK. Then work
> through the ideas in BRIEF.md in parallel, using this machine's cores. Run every long job as a nohup driver in
> `box/drivers/`, with done markers, so it survives you. Before each idea, add a claim line to `docs/LOOP_CLAIMS.md`
> on `main`. Gate every new family with `box/gate.py`. Log every result in `box/RESULTS.md` and commit to
> `claude-dev`, pulling with rebase first and never force-pushing. Never touch Adarsh's branches. Never upload to the
> leaderboard. When a family passes, build its final, `gate.py keep` it, and write a candidate CSV with `gate.py
> write`. Upload it with `python box/ghrel.py upload box-candidates <csv>`. Then
> tell me its file name, held-out delta and folds. Keep going until I say stop. If you're blocked on a permission or
> on something only I can do, say so plainly.

## Getting a candidate onto the board (Luka, on the laptop)
```bash
gh release download box-candidates --repo Lukallo/Huawei-TechArena-2026 --pattern "box_*.csv" --clobber
```
Then upload the newest file in the portal.
