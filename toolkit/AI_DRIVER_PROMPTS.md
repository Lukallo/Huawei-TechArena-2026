# AI-driver prompt playbook (Phase 2 onsite, 14–15 Nov)

Owner: Tanmai (AI-assistant driver). Copy a prompt, fill the `{…}` slots, paste into Claude / ChatGPT on a **laptop**.
Fits `toolkit/CHEATSHEET.md` page 3 and the round checklist on page 4.

## Rules for the AI driver (from CHEATSHEET p1, p3)

- AI chat on laptops only. **No agent connects to the VM**: no SSH, no auto-run, no fetching logs. The VM operator
  types or pastes every command by hand.
- We hand the operator **code and exact commands**. The operator decides whether to run them.
- Never paste other teams' outputs or work into a chat, and never use them.
- Paste the **profile** (`profile.txt`), errors and small samples, not whole data files. If the organisers say data
  must not leave the VM, paste only the schema. **[ask on day 1]**
- Every change the AI writes still goes through the gate owner (`toolkit/valid.py`) before it ships.

---

## 0. Start of every new chat: paste this first

```
You're helping a team in an onsite ML hackathon (Huawei TechArena 2026, Phase 2). Constraints:
- Each round: our agent and rival agents each offer ONE item to the same simulated user; the user picks one or none.
  4 rounds: develop -> submit model files + inference code -> organisers run it on NEW data with a TIME LIMIT
  (only predictions written before the cut-off are scored) -> responses released.
- VM: Ubuntu 24.04, Python 3.12, one H100 (CUDA 13.0). Prefer numpy + lightgbm; fewest dependencies.
- Our repo already has: toolkit/anytime.py (cheapest-first inference under a time limit), toolkit/valid.py
  (pre-registered paired gate), toolkit/gbdt.py, toolkit/load.py, phase2/INTERFACE.md (candidates / score / policy).
- Phase 1 findings (may carry over): user and item tastes are unit vectors on an 8-dim sphere, no item bias;
  choice = softmax over offers plus a per-user no-click option; repeat bonus for items in the last 20 clicks;
  re-offering a user's recent clicks beat co-click > random > popular in our toy market.
- A human types every VM command. Give me code and exact commands, short, with what each step does.
Reply concisely. Ask me before assuming anything about the data format.
```

---

## 1. T+0: rules arrive

```
Here are this round's rules: {paste}.
Pull out, as a short table: time limit (and whether model load counts), GPU at inference yes/no, input files and
format, required output file and columns, the metric, number of rivals, what feedback we get. List anything
unclear as questions for the organisers.
```

## 2. T+15: first look at the data

```
Here is `python -m toolkit.load DATA_DIR` output: {paste profile.txt}.
1) Which file and column is each of: user id, item id, time, history, target/response? 2) Does any user have
several test events (possible label leak: CHEATSHEET p1)? 3) How should our validation split mimic the test?
Answer in a table, then the exact pandas/polars code to build the split.
```

## 3. Adapt our agent to their format

```
The organisers' required interface/output is: {paste spec or example file}.
Our agent uses phase2/INTERFACE.md: {paste INTERFACE.md}. Write the thinnest adapter that reads their input,
calls candidates/score/policy, and writes their output through toolkit/anytime.py with a popularity stage 0.
Keep it one file, numpy + lightgbm only. Then give the exact command to test it on 100 rows.
```

## 4. Baseline in the first hour

```
Write a stage-0 baseline for {task}: {popularity / prior rule}. It must cover every row in seconds and plug into
toolkit/anytime.py as Stage("pop", fn). Show the run_anytime call with budget_s = {limit} - 60 and the command
to dry-run it with a timer.
```

## 5. Something broke

```
The operator ran: {command}
Error: {paste the last 30 lines}
Context: {file name + the function it fails in}.
Give the most likely cause and the SMALLEST fix (a diff), then one command to confirm it's fixed.
Don't rewrite anything else.
```

## 6. Too slow / time limit

```
budget_table output: {paste}. Time limit {limit}s, model load {x}s.
Which stages fit in 0.7 x the limit? What's the cheapest change to make {stage} fit (fewer candidates, smaller
model, batching, float32)? Give the change and the re-profile command.
```

## 7. Round results came back (with the strategist)

```
Round {N} results: {paste our score/share, rivals if given}. Last round: {paste}.
Our strategy (to be written after the Phase 2 brief): play it safe; if we lose, change ONLY the part that lost.
Write code that splits our result by user group: empty history, 1-4 clicks, 5-19, 20 (full).
Which group did we lose most on? Suggest ONE targeted change for that group only.
```

## 8. Learning from released responses (exposure)

```
Released responses look like: {paste sample}. Our offers changed which items users saw, so clicks reflect
exposure too (Schnabel 2016, propensity weighting). How do we add these responses to training without
over-trusting items we pushed ourselves? Give the minimal weighting code.
```

## 9. Before shipping a change: gate

```
I want to ship: {change}. Write the toolkit.valid.preregister(...) call BEFORE we look at results, then the
gate(...) call comparing it to the current agent on our validation split (paired, same seed, groups = users).
What does PASS need?
```

## 10. Freeze (30 min before deadline)

```
We freeze in 30 min. Checklist for the submission folder {paste `ls -R`}: does every file the inference code
imports exist, are paths relative, are seeds fixed, does stage 0 cover every row? Give a fresh-shell dry-run
command with a timer.
```

## 11. Notes for the presenter (end of each round)

```
Summarise round {N} in 3 lines for our jury slides: what we changed and why, local vs external score
{paste both}, what we learned about the simulator. Only use the numbers I gave you.
```

---

## Habits that save time

- One chat per task, start with block 0. Long chats drift and forget the constraints.
- Always ask for **a diff + one test command**, not a full rewrite.
- Read the code before handing it to the operator; if you can't explain a line, ask the AI to explain it first.
- Keep a `prompts.log` (what you asked, what shipped) for the presentation's "how did you use AI tools?" question.
