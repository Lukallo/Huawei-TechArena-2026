# Phase 2 portable toolkit

Copy this folder to the venue VM by hand (`scp -r toolkit/ vm:`). **No agent operates on the VM**: a human types every command.
Requires Python 3.12+ and numpy. Self-tests: `python toolkit/test_anytime.py` (about 8 s, CPU only).

## anytime.py: inference under a time limit with partial scoring
Rule: past the inference time limit, execution is cut off and only the predictions returned so far are scored.

```python
from toolkit.anytime import Stage, run_anytime, profile_stages, budget_table
stages = [Stage("pop", pop_fn),                          # cheapest first: must cover every row in seconds
          Stage("gbdt", gbdt_fn, setup=load_gbdt),       # setup = model load, timed against the budget
          Stage("blend", blend_fn, setup=load_blend)]    # best last
print(budget_table(profile_stages(X, stages), n_rows=len(X), budget_s=LIMIT))   # do this FIRST each round
run_anytime(X, stages, "preds.csv", ids=ids, budget_s=LIMIT - 60, safety_s=30, mode="replace")
```

- `mode="replace"`: the output is one file. Stage 0 writes every row atomically, then better stages upgrade chunks, with
  atomic snapshots. **Tested:** after SIGKILL or SIGTERM mid-run, the file holds every row.
- `mode="append"`: rows are scored as they stream. Each chunk uses the best stage whose measured speed still finishes
  every remaining row, then flushes and fsyncs. `out_path="-"` writes to stdout.
- **Set `budget_s` well below the announced limit.** The isolated VM may be slower than ours, and model loading counts.
  Keep stage 0 trivially fast (a popularity or prior constant). Its job is to make sure no row is ever missing.
- Each stage fn takes a row slice (numpy, pandas or dict of arrays) and returns a 1-D float array of the same length.
- Adapting to the real format is ~10 lines: change `header`, `fmt` and the `ids`, or wrap `write_atomic`. Ranked lists
  or one row per user: make each "row" a user and the prediction a string, or extend `_fmt`.
- The writer's JSON report (`log_path=`) gives rows per stage and seconds per row: keep it for the presentation.

**Not yet done:** the validation harness, data loader, GBDT and GPU templates, cheat sheets. See `box/STATE_PHASE2.md` §3.
