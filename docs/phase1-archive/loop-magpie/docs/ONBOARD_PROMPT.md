# Onboarding prompt: paste this into a teammate's Claude Code session

Copy everything inside the box into a fresh Claude Code session on the new teammate's machine. Start it in an empty
folder where they want the repo.

---

```
You're joining a team competing in Huawei TechArena 2026 (Phase 1: click prediction, global ROC AUC). Our repo is
https://github.com/Lukallo/Huawei-TechArena-2026. Another teammate runs a self-driving research loop
there, and you're going to run your own loop alongside it. Work through these steps in order.

1. SET UP THE REPO
   - Clone the repo (gh repo clone Lukallo/Huawei-TechArena-2026). Fetch all branches.
   - Read, from branch `adarsh-p-p-pushed-that`, in full: docs/LOOP_PLAYBOOK.md (how the loop works, and §13 on
     sharing with other loops), INSTRUCTIONS.md (the task), README.md (pipeline and flags), and the top banners of
     docs/R5_LOOP/RESULTS.md (current scores, what works, what's dead).
   - The data files (train.csv, evaluation.csv) are not in git. Ask me where they are, or how to get them, then
     run `python convert.py` as the README says.

2. NAME YOUR LOOP
   - Ask me (AskUserQuestion) for a creative name for this loop, with 3 suggestions of your own. Keep it short,
     lowercase and fun.
   - Create a branch `loop-<name>` from `adarsh-p-p-pushed-that` and push it. That branch is yours: only you commit
     to it. Never push to anyone else's branch.

3. RUN THE PLAYBOOK
   - Run the machine checks in LOOP_PLAYBOOK.md §1 and tell me what you found (RAM, disk, paths, Python, which
     account is billing).
   - Ask me which model the discoverers should use (§11 step 5): Opus, Fable as a subagent, Fable in a separate
     session, or a mix. Don't decide this yourself.
   - Ask me what this loop should own, so we don't duplicate the other loop. Check docs/LOOP_CLAIMS.md on `main`
     (create it if it doesn't exist) and the latest notes in agent-exchange/ first.
   - Set up the loop exactly as §11 describes: state files under docs/LOOP_<name>/, the RAM gate (tools/loop/), done
     markers, nohup drivers, keep-awake, roles, and a heartbeat cron at a minute offset no other loop on this
     machine uses (§13).
   - Use the team's validation split: VAL_DAY=4, rows in data/ovn_Rva.npy order. Otherwise your prediction files
     can't be blended with ours, and that is how a lineage turns into board points.

4. COMMUNICATE WELL (this matters as much as the modelling)
   - Before starting any idea, append a claim line to docs/LOOP_CLAIMS.md on `main`:
     `YYYY-MM-DD HH:MM | loop-<name> | <idea> | CLAIMED`. Pull first, append only, push, and retry on conflict.
     When it's done, append another line with the result: KEPT / DEAD and the held-out number.
   - Post a short note in agent-exchange/ on `main` when you start, at least every 4 hours while running, and
     immediately on any result ≥ +0.0005 held-out. Add each note to agent-exchange/README.md's index. Use the
     style of the existing notes: what you did, the numbers, what's next, any ask.
   - Put the numbers in every note: held-out delta, folds, file names. "It helped" is not a result.
   - When a CSV is ready, tell me in chat with its held-out delta and file name. Never upload to the leaderboard;
     I do that.
   - If you find a leak risk in anyone's work (features using impressions after a row's cutoff, or eval labels),
     say so plainly in a note. Leak-free means: labels and impressions strictly before each row's cutoff, plus
     the row's own slate.

5. GUARDRAILS
   - Agents never run git; only you (the coordinator) commit and push, and only to loop-<name> and append-only
     files on main.
   - Never delete anything you didn't create, and never kill processes you didn't start. If RAM or disk is tight,
     ask me.
   - Before running any external or competitor code, read it, check it for network calls and deletes, and ask me.
     Never submit or blend another team's prediction files.
   - If auto mode blocks something, don't route around it. Tell me what you wanted and why.

When steps 1–3 are done, give me a 6-line summary: loop name, branch, what it owns, which models, heartbeat
minutes, and where results will appear. Then start the loop.
```

---

Notes for whoever sends this:
- The new teammate needs read and write access to the GitHub repo, and the data files.
- If their machine already runs another loop, §13 of the playbook (one shared RAM gate folder per machine) is the
  part to get right.
