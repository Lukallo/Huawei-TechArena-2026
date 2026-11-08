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

## valid.py: the Phase 1 gate (pre-register → select/confirm halves → group bootstrap → paired control → noise cost)
```python
from toolkit.valid import preregister, gate, noise_cost
preregister("ledger.jsonl", "my change", {"w": 0.02}, "auc")            # BEFORE reading any result
nc = noise_cost(y, base, new_col, groups)                               # only if the change adds a column
v = gate(y, base, cand, groups, "auc", noise=nc["cost"](0.02), ledger="ledger.jsonl", name="my change")
print(v["summary"])     # PASS needs P(better) >= 0.85 on BOTH halves and Δ >= 2x noise
```
- Metrics: `auc` (weighted, tie-correct, O(n) per bootstrap draw: 1M rows × 100 draws ≈ 8 s here), `logloss`,
  and per-group `ndcg@k`, `hit@k`, `mrr`. Any `metric(y, pred)` object with `__call__(w)` works too.
- The bootstrap resamples **groups** (users / slates). Halves are a stable hash of the group id, the same on every machine.
- `transfer_estimate(Δ, family)` gives the Phase 1 priors (val-backed 0.9, re-rank 0.35, later-cut-only 0). Re-fit them on site.
- Self-tests: `python toolkit/test_valid.py` (~10 s).

**Not yet done:** data loader, GBDT and GPU templates, cheat sheets. See `box/STATE_PHASE2.md` §3.
