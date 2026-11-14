# Handoff for Claude Code: Huawei Tech Arena 2026, Phase 2 (Nihal)

Paste this into Claude Code at the start of a session, or point it here: "Read `nihal/HANDOFF.md` in
https://github.com/Lukallo/Huawei-TechArena-2026 and follow the repo's AGENTS.md."

## 0. Who and where
- I'm Nihal (signs as Nihal, GitHub `nihal-m030`), on Luka Cvetkovic's team (TCD). Luka is team lead and organiser contact.
- Repo: **https://github.com/Lukallo/Huawei-TechArena-2026** (private). `main` is the Phase 2 branch.
  Clone: `git clone https://github.com/Lukallo/Huawei-TechArena-2026.git && cd Huawei-TechArena-2026`
- The final is **onsite at the Clayton Hotel Cardiff Lane, Dublin, Sat 14 – Sun 15 Nov 2026** (Irish time = UTC).

## 1. Repo rules you MUST follow (full text: `AGENTS.md`, `CLAUDE.md`)
1. Before writing code, read `README.md`, `coord/STATE_PHASE2b.md`, `coord/CLAIMS.md`, `coord/ROLES.md` and the open PRs.
   If it's already built or claimed, say so and don't rebuild it.
2. Claim first: append one line to `coord/CLAIMS.md`
   (`YYYY-MM-DD HH:MM | Nihal (nihal) | what | branch | CLAIMED`), then a DONE/DEAD/DROPPED line when finished.
   If you can't push to `main`, open a **draft PR** titled `[claim] ...` with the claim line as its first commit.
3. Code goes on `nihal/<topic>` branches with a PR. Only Luka or Adarsh merge into `main`. Never force-push.
4. **No agent touches the venue VM.** No SSH, no running commands there. You write code and commands on the laptop;
   a person types them on the VM. VM command history is monitored.
5. Never submit to the organisers (Luka does). Never use other teams' code. Never commit data, keys or files over ~50 MB.
6. Run the tests for anything you touch and paste results into the PR (CI: `toolkit/test_*.py`,
   `phase2/market/test_market.py`; also run `venue/solution/test_solution.py` and `nihal/test_round_tools.py` by hand).

## 2. The task (organisers' PDFs, 13 Nov)
- Recommender marketplace, **4 rounds**: data release → train on our H100 VM → submit `model.zip` → after the deadline it runs
  **once** on a sealed H100 box → score → that round's pooled slates and user picks are released as new training data.
- `model.zip` holds `solution.py` with `def predict(data_dir, batch_size=256)`, a **generator** yielding
  `[(rowid, itemID), ...]`, **both strings**, exactly one item per `x_pred.csv` row.
- **240 s wall clock including imports and model loading.** Yield as you go: what was yielded before a crash or timeout is kept.
- A **duplicate rowid or an itemID not in `catalog.csv` stops the run** (`invalid_output`); earlier batches still count.
- Only recommend items whose `[valid_from, valid_to)` contains the row's timestamp; otherwise the row scores 0.
- Score per row = P(the simulated user picks our item | they click something on the slate pooled from every team).
  It's an expected value, deterministic. **Teams offering the same item each get full credit.** Total = sum (or average) over 4 rounds.
- Cold start is real: unseen users in `x_pred`. `catalog.csv` is the full item vocabulary; feedback covers only part.
- Feedback is a cumulative snapshot: use the current round's copy, or dedupe by `event_id`. Never concatenate releases.
- `pd.read_json(lines=True)` turns timestamps into datetimes: pass `convert_dates=False`.
- Scoring env: only the preinstalled packages (`phase2-image-packages.txt` in our Claude project; torch 2.11, lightgbm 4.7,
  xgboost 3.4, catboost, implicit, faiss-gpu, polars, duckdb...). Packages pip-installed on the VM **don't exist at scoring**,
  and `check-submission` will still say OK. Vendor extras with `pip install --target vendor PKG` + `sys.path.insert`.

## 3. Schedule
| Sat 14 Nov | | Sun 15 Nov | |
|---|---|---|---|
| 11:30–13:00 | Round 1 (part 1) | 10:00–13:00 | Round 3 |
| 14:00–15:30 | Round 1 (continued) | 14:00–16:00 | Round 4 + presentation prep |
| 16:00–19:00 | Round 2 | 16:30 | Top 6 announced; 17:00 finalist presentations |

## 4. What already exists (don't rebuild it)
- **Release `venue-v2`** (`venue/solution/`): `solution.py` (plain lane A greedy over valid items, guard against dup/off-catalogue,
  popularity fallback if the model isn't ready, timed from import), `build_zip.sh DATA_DIR [EXTRA_EVENTS|-] [--fast]`,
  `check_local.py model.zip DATA_DIR` (must print CHECK PASS), `test_solution.py`. Three independent reviews.
- Lane A offer scorer (`phase2/offer/`), SASRec (`phase2/sasrec/`, review pending), marketplace sim (`phase2/market/`),
  OPE + solver (`phase2/policy/`), toolkit (`toolkit/anytime.py`, `valid.py`, `load.py`, `gbdt.py`, `slatenet.py`).
- **Venue step-by-step: `toolkit/CHEATSHEET.md` page 3** (S1–S20). The VM has no GitHub access: code goes over by tarball / scp.
- Open item: `ID_OUTPUT` / `ROWID_OUTPUT` at the top of `venue/solution/solution.py` (default "str", which matches the README).

## 5. My starter tools (`nihal/`, branch `nihal/round-tools`)
Real-data analysis that didn't exist yet. pandas + numpy only, so they run in either VM venv or on a laptop copy.
```bash
# At round open (first 10 minutes): cold-user share, valid items per row, catalogue churn, top clicked items
python nihal/profile_round.py ~/data/round-1/phase-2-round-1-input --verify
python nihal/profile_round.py ~/data/round-2/phase-2-round-2-input --prev ~/data/round-1/phase-2-round-1-input

# Our model.zip's predictions as CSV (unzip first; use the scoring venv)
python nihal/dump_preds.py unzipped_model/ ~/data/round-1/phase-2-round-1-input preds_r1.csv

# After a round: league table of winning items + our realised share given click
python nihal/review_round.py ~/data/round-1/phase-2-round-1-input ~/data/round-1/phase-2-round-1-labels.csv --ours preds_r1.csv

python nihal/test_round_tools.py   # 14/14 on synthetic data
```
Note: `review_round.py`'s "realised share" is a noisy estimate from actual picks. The official score uses the simulator's
expected probability.

## 6. Good next tasks for Claude Code (claim each one first)
- After round 1 labels land: compare `review_round.py` league winners with what lane A offered; where do we lose?
  Look at cold vs warm users separately.
- A cold-user policy test: popular-now vs recent-trending vs lane A fallback, scored on the released labels (gate it and
  use a shuffled control, as `coord/STATE_PHASE2b.md` "Lessons" says).
- Help on the presentation (`toolkit/PRESENTATION.md`) with real per-round numbers for Sunday.
