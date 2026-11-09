# Phase 2 code map, in plain English

Written by Tanmai. For the AI driver and anyone new: what each folder does, and **which file to point Claude at** when
something comes up. Written 9 Nov; check the files themselves if this falls behind.

## The big picture

A round on the day goes: **data in → our agent picks one item per user → that choice is written out before the
time limit → results come back**. The code is split the same way:

| Folder | Plain English | Think of it as |
|---|---|---|
| `toolkit/` | Tools that work whatever the rules turn out to be | The team's toolbox |
| `phase2/offer/`, `phase2/sasrec/` | Two different "brains" that decide what to offer (lanes A and B) | The players |
| `phase2/market/` | A fake marketplace with fake rivals, to practise in (lane C) | The training pitch |
| `rehearsal/` | A dress rehearsal of the day, built from Phase 1 data | The friendly match |
| `coord/` | Who is working on what, the roles table and the Phase 2 state notes | The team noticeboard |

---

## `toolkit/`: the toolbox

| File | What it does | Point Claude at it when… |
|---|---|---|
| `anytime.py` | Writes a quick, rough answer for **every** user first, then upgrades answers while time is left. If the time limit cuts us off, everyone still has an answer | Anything about the time limit, or "our output was incomplete" |
| `valid.py` | The safety check ("gate"): is a change *really* better, or just luck? Write down the test before looking, then compare on two halves | Prompt 9: before shipping any change |
| `load.py` | Looks at unknown data files and guesses which column is what | Prompt 2: first look at the day's data |
| `gbdt.py` | Template for LightGBM / XGBoost, the workhorse model from Phase 1 | Building or retraining a model |
| `slatenet.py` | A neural-network template for the GPU. **Never tested on a GPU yet**, so test it first | Someone wants to use the H100 |
| `distill.py` | Trains a small, fast copy of a big slow model, so the quick first answer is already good | "Our good model is too slow" |
| `CHEATSHEET.md` | Four printable pages: rules, the gate, who types what, the time checklist | Always: read it before the day |
| `AI_DRIVER_PROMPTS.md` | Your prompts for the day | Every round |
| `requirements-venue.txt` | The exact package versions to install on the venue machine | Install errors |

## `phase2/`: the brains and the pitch

`phase2/INTERFACE.md` is the shared plug: every brain answers the same three questions, so the team can swap one
for another:
1. **candidates:** shortlist ~50 items per user
2. **score:** how likely is the user to pick each one?
3. **policy:** pick the ONE item to offer (optionally avoiding what rivals will probably offer)

| Folder | Brain | In plain English |
|---|---|---|
| `phase2/offer/` | **Lane A** | Learns tastes from who clicked what (SVD vectors, co-clicks), then a LightGBM model scores each item. Fast (~5 s), CPU only |
| `phase2/sasrec/` | **Lane B** | A transformer (like a mini ChatGPT for click histories) that reads a user's clicks in order and predicts the next one. Wants the GPU |
| `phase2/market/` | **Lane C, the practice pitch** | `sim.py` is the fake marketplace; `run_round.py` runs a round; `rivals.py` are the fake opponents |

**The practice agents in `phase2/market/agents/`:**

| Agent | Strategy |
|---|---|
| `baseline` | Re-offer the user's last click, else the most popular item. Simple and safe |
| `compete` | Score every item, then avoid the ones rivals will probably also offer (no point splitting a win) |
| `learner` | Tries several strategies early, then sticks with whichever earned the most picks: learns between rounds |
| `laneA` | Lane A's brain plugged into the market |
| `tests/` | Deliberately broken agents (crash, too slow, garbage output) to check the market handles them |

**The rivals in `rivals.py`:** `popular` (most clicked), `recent` (re-offers your last click: strong, because
users get a bonus for repeats) and `coclick` ("people who clicked this also clicked…").

## `rehearsal/`: the dress rehearsal

| File | What it does |
|---|---|
| `RUNBOOK.md` | The rehearsal timetable and who types what |
| `make_rounds.py` | Builds 4 practice rounds from Phase 1 data, hiding the answers |
| `score.py` | Scores a submission the way we expect the venue to: hard time limit, only finished rows count |
| `example_submission/` | A minimal working submission to copy from |
| `marketplace.py` | An older, simpler toy market (replaced by `phase2/market/`) |

## Quick lookup: "something happened, where do I look?"

| On the day… | Look at / paste to Claude |
|---|---|
| The rules arrived | `toolkit/CHEATSHEET.md` page 4, then prompt 1 |
| New data, unknown format | `toolkit/load.py` output, then prompt 2 |
| Their format ≠ ours | `phase2/INTERFACE.md`, then prompt 3 |
| Out of time / output incomplete | `toolkit/anytime.py`, then prompt 6 |
| "Is this change actually better?" | `toolkit/valid.py`, then prompt 9 |
| Want to try a strategy before submitting | `phase2/market/run_round.py dry`, with the agents in `phase2/market/agents/` |
| Rivals are copying our picks | `phase2/market/agents/compete/` (avoid-rivals logic) |
| Install or GPU errors | `toolkit/requirements-venue.txt`, CHEATSHEET page 4 "Risks" |
