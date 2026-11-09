# Phase 2 offer-agent interface (shared by lanes A, B, C)

Format (FACT, webinar slides 6/8): each agent makes ONE offer per listener; the simulated user responds to all offers;
4 rounds; responses are released between rounds. Exact on-site data format is unknown: keep adapters thin.

Python, in-process:
```python
History = list[tuple[int, int, int]]          # (item_id, timestamp, response) ; response 1 = click/choice, 0 = shown-not-chosen
def candidates(histories: list[History], k: int) -> np.ndarray          # (n_users, k) int item ids, -1 = padding
def score(histories: list[History], cand: np.ndarray) -> np.ndarray      # (n_users, k) float p(click), -inf on padding
def policy(scores: np.ndarray, cand: np.ndarray, rival_p: np.ndarray | None, **knobs) -> np.ndarray   # (n_users,) item ids
```
`rival_p[u, j]` = estimated probability that a rival also offers cand[u, j] (None = ignore rivals).

Files: lane A `phase2/offer/`, lane B `phase2/sasrec/`, lane C `phase2/market/`. Toolkit: `toolkit/anytime.py`,
`toolkit/valid.py`, `toolkit/gbdt.py`. Synthetic data: `python make_synth.py --out DIR` (Phase 1 format; generator facts
in its docstring). Item ids in histories are dense ints after factorising the string ids.
