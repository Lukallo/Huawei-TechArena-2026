# Phase 2 runbook: what to do on the day (14–15 Nov)

Owner: Tanmai. Draft written 9 Nov, before the Phase 2 rules are out. **`[TBD]` = fill in once the rules page or
the organisers answer** (see `docs/PHASE2_PREP.md` §4). Commands for the agent and the round update don't exist
yet: they come from jobs #2 and #4.

**Setting:** onsite, our laptops plus one organiser H100, organisers' RAM, **no outside compute** (no boxes, no
cloud runs). Four rounds of develop → submit → they evaluate → results released.

**Golden rule:** always keep a last known good model that we can resubmit in one minute. A crash scores zero; a
slightly worse model doesn't.

---

## A. Before we arrive (by Thu 13 Nov)

- [ ] Everyone has the repo cloned at the **same commit**: `git pull && git rev-parse --short HEAD` → post the hash in the group
- [ ] Everyone has installed `requirements.txt` and run `bash tests/smoke_test.sh` (and `python agents/test_agents.py synth`)
- [ ] Item vectors, fitted constants and `data/*.npz` cached on **every laptop** (no 7 GB CSV needed onsite)
- [ ] Agent v0 (job #2) packaged and tested from a fresh clone: `[TBD command]`
- [ ] Rules answers copied into `PHASE2_PREP.md` §4: interface, score, items per offer, feedback, time and RAM limits
- [ ] Round decision rules agreed (`docs/STRATEGY_PHASE2.md`, step 5)
- [ ] Roles agreed (section D)

## B. Every round, in order

Target times assume ~60 min between rounds `[TBD real gap]`. If the gap is shorter, skip step 4 and submit the
last known good model with only a refit.

| # | Step | Who | Command / action | Time |
|---|---|---|---|---|
| 1 | **Save results.** Copy the round's results into `rounds/round<N>/` and commit them | Strategist | `git add rounds/round<N> && git commit -m "round N results"` | 5 min |
| 2 | **Check the data.** Right number of users/rows, no missing ids, same format as last round | Strategist | `[TBD check script]` | 5 min |
| 3 | **Read the score.** Our share vs rivals, vs last round. Pick the action from the strategy doc | Strategist + team | Write 3 lines in `rounds/round<N>/notes.md` | 10 min |
| 4 | **Change the agent** (only what the strategy doc says) | Agent owner | `[TBD]` | 20 min |
| 5 | **Refit** user tastes and item vectors on the new data | Round-loop owner | `[TBD job #4 command]` (base: `end2end.py`, `sphere_fit.py`) | ≤10 min |
| 6 | **Test in the arena.** New agent vs last good one and the rivals; must not lose to last good | Strategist | `python agents/arena.py <data>` | 5 min |
| 7 | **Package + timing.** Fresh-run check, log run time and peak memory | Packaging owner | `[TBD]` + `/usr/bin/time -v <run command>` | 5 min |
| 8 | **Submit**, then check it was received. Never re-upload without checking first | One named person | `[TBD submission method]` | 5 min |
| 9 | **Tag it.** This becomes the new last known good | Strategist | `git tag round<N>-submitted && git push --tags` | 1 min |

## C. If something goes wrong

| Problem | Do this |
|---|---|
| New agent crashes or fails a check | Submit the last known good tag: `git checkout round<N-1>-submitted` → package → submit |
| Running out of time | Skip steps 4 and 6; refit only and submit. With under 10 minutes left, resubmit last known good unchanged |
| Run is too slow or uses too much memory | Shrink the model (fewer users refit, smaller K), never submit something untimed |
| Scores look wrong or impossible | Re-check step 2 before changing anything; the data may have changed format |
| Laptop dies | Every step runs on any team laptop: same commit, cached data |
| Two people editing the same file | One owner per file per round (section D); everyone else proposes in chat |

## D. Roles onsite

| Role | Person | Owns |
|---|---|---|
| Strategist + runbook | Tanmai | Steps 1–3, 6, 9; calls the round decision; keeps `rounds/` notes |
| Agent | `[TBD]` | Step 4, agent code |
| Round loop / refit | `[TBD]` | Step 5 |
| Packaging + submit | `[TBD]` | Steps 7–8 |

## E. After each round, write down (3 lines in `rounds/round<N>/notes.md`)

1. Our score / share, and the change from last round
2. What we changed and why (which strategy-doc rule)
3. What we'll try next round
