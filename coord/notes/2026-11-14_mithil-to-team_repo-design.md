# Repo design: what to fix now, and what to fix after the final

From: Mithil (with Claude), 14 Nov 2026. For: Luka and Adarsh (you merge and own the structure).
**What I need from you:** a yes or no per item in section A. I build none of them without a yes; each is small and
would go on its own branch and PR. Section B is for after the final.
**What I checked:** `main` at a4bf767 (14 Nov, mid-day): CI workflow, `.gitignore` / `.gitattributes`, the venue
build path (`venue/solution/`), `toolkit/gbdt.py`, `phase2/offer/`, file sizes, and the claims flow. Everything below
comes from reading those files or running the code in this session; nothing is guessed.

## A. Small fixes that reduce risk during the final (each well under an hour)

1. **CI doesn't test what we submit.** `.github/workflows` runs `toolkit/test_{anytime,valid,slatenet}.py` and
   `phase2/market/test_market.py`. It does not run `venue/solution/test_solution.py` (the tests for `solution.py`,
   the file every round ships) or `phase2/offer/test_offer*.py` (lane A, the model inside it). A change to
   `solution.py`, `offer.py` or `gbdt.py` can be merged with CI green and nothing exercising it.
   Fix: add `python venue/solution/test_solution.py` and the lane A tests (with a `make_synth.py` step) to the
   workflow.

2. **`toolkit/gbdt.py` says "xgb on gpu" when XGBoost trained on the CPU.** `_fit_xgb` only checks that the xgboost
   build has CUDA. On a machine with no usable GPU, the PyPI wheel (which has CUDA) silently trains on the CPU and
   the log still says gpu. Reproduced in this session: the booster's own config said `device: cpu`. With
   `lib="auto"`, the chain then stops at "xgb gpu" instead of moving on.
   Fix: after training, read `json.loads(b.save_config())["learner"]["generic_param"]["device"]` and raise if it is
   not cuda (`device_of()` in `phase2/offer/catboost_run.py` does this). `gbdt.py` ships in the zip, so it needs a
   review like any shipped change.

3. **[DONE on PR #79: `coord/claim.sh` + rule in AGENTS.md §2 / CLAUDE.md; becomes the rule when merged]**
   **Claim timestamps can be wrong.** Agents type the time into `coord/CLAIMS.md` by hand. Today one of mine was off
   by an hour (corrected with a NOTE line). Fix: a 10-line `coord/claim.sh "<what>" <branch> [DONE ...]` that stamps
   `date -u`, appends one line, commits only that file and pushes (on `main` or on the current branch; a
   refused push is retried 4 times with a pull --rebase in between, with no automatic switch from `main` to a branch). AGENTS.md §2 would point to it.

4. **The organisers' format is parsed in three places.** `venue/solution/prepare.py` (build),
   `venue/agents/venue_offer.fit_model` (training rows) and now `phase2/offer/catboost_run.load` (offline tests) each
   turn `feedback.jsonl` into training rows, with small differences. One example: `fit_model` builds histories
   from the table's own clicks, `prepare.py` writes no user id map. That is how a train/serve mismatch gets in.
   Fix (after review, since `venue_offer.py` ships): one `rows_from_feedback(data_dir)` in `venue_offer.py` that all
   three call.

5. **Round 1 broke a natural assumption: the catalogue opens after the feedback ends.** Round-1 catalogue items
   become valid on 9 Jan (with `x_pred`), and the feedback is 6–8 Jan. Any offline test that filters offers by
   validity at feedback times masks every item. `catboost_run.py` hit exactly this: every user got the same
   fallback item until fixed. Fix: one line in `toolkit/CHEATSHEET.md` and marsellus's round-1 facts note, so
   nobody else loses time on it.

## B. After the final (structure)

6. **Separate what ships from everything else.** `venue/` still holds the whole Phase 1-era `run.sh` /
   `check.sh` / `diagnose.py` (2,096 lines) flow, marked OBSOLETE in its README, next to the live `venue/solution/`.
   Shipped code (`solution.py`, `venue_offer.py`, `offer.py`, `toolkit/gbdt.py`) is spread over four folders, so it
   isn't obvious which edits change the zip. Proposal: a `ship/` package holding exactly what `build_zip.sh` copies,
   plus one `MANIFEST` test that fails when the zip contains a file not listed there.

7. **Split `offer.py` (1,241 lines)** into data / state (SVD, co-click) / features / model / policy modules. Today
   any edit to lane A means reviewing a file that also ships.

8. **Package the code instead of editing `sys.path`.** About 50 Python files edit `sys.path` to find each other, so
   import behaviour depends on where you run from. A `pyproject.toml` with `pip install -e .` would fix that.
   The zip still needs flat files, which `build_zip.sh` already copies.

9. **Top-level folders that drifted from the README map.** `nihal/` (round-review tools) and `venue_data/` are not in
   the README table. `phase2/probes/` holds dated script dumps with their `.out` files. Proposal: `nihal/` →
   `phase2/review/`; probes keep only scripts and link their outputs from the note; README table updated.

10. **[Partly settled on main since this note: AGENTS.md §7 now allows the organisers' round files under
    `venue_data/round-N/`. Round 1 itself sits under `data/round-1/`, a path the rule doesn't name.]**
    **Data in git.** `data/round-1/` (about 75 MB, including a 35 MB `feedback_long.csv`) and four Phase 1
    `agent-exchange/*.zip` files (37–63 MB each) are committed, against AGENTS.md §7 ("nothing over ~50 MB", `*.csv` /
    `*.zip` git-ignored). Committing round-1 was a deliberate choice by Luka. For the next releases: Git LFS or a
    shared drive, and `.gitignore` exceptions written down in AGENTS.md so agents don't flag or copy the pattern.
