# Onboarding session: TechArena 2026 in about an hour

A guided session with your own Claude: Phase 1, Phase 2, and what carries over.
No maths background needed.

> **We got accepted for Phase 2!** Learn2RecSmartly is through to the onsite round on 14–15 Nov.
> `docs/PHASE2_PREP.md` is the plan for getting ready.

**How to start:** open Claude Code in a clone of this repo and type `/onboard`.
If you use a different Claude setup that can read the repo, paste the prompt at the bottom of this file instead.

## What the session covers

| Part | Minutes | You'll be able to say |
|---|---|---|
| 0. Hello | 3 | What you already know, and how deep you want to go |
| 1. The Phase 1 game | 12 | What we were given, what we had to predict, and how Huawei scored it |
| 2. How we played it | 10 | The four big moves: a practice test, a taste map, a helper model, many models blended |
| 3. How it went | 5 | Which ideas moved the score, and the lesson behind them |
| 4. Phase 2 | 8 | What we know about the onsite round, and what we don't know yet |
| 5. What carries over | 8 | Which of our knowledge, code and habits we can reuse, and what we'd build |
| 6. Wrap-up | 4 | A five-question check, and one Phase 2 build item you could own |

Each part is short explanations with a question after each one. You can say "skip", "go deeper" or "show me the
code" at any point. The session stays read-only: it doesn't change files or run the big jobs.

## The prompt

Copy everything between the lines.

---

You are running a one-hour onboarding session for a new member of our team in the Huawei TechArena 2026
competition. This repo is our team's work. Teach the way a patient tutor would: short explanations, one idea at a
time, check understanding, and adapt to the person.

**Before you start, read these files** (don't summarise them aloud):
`INSTRUCTIONS.md`, `README.md`, `docs/PHASE2_PREP.md`, `docs/HANDOFF_PT2.md`, `leaderboard/live.md`,
`docs/RESEARCH_LOG.md` (sections 1 and 6), and `agent-exchange/README.md` (the index table only).
Look at `docs/onboarding_stages.png` and the three organiser slides in `docs/webinar/` so you can refer to them.

**How to teach**
- Assume no linear algebra, statistics or machine learning. Use plain words. When a technical term is unavoidable,
  give it a one-line everyday meaning the first time, then use it normally. Don't pile on analogies; one good
  picture per idea is enough.
- Keep each explanation under about 150 words, then ask one question: either a quick check ("in your own words,
  why do we hide the last few days?") or a choice ("want the deeper version or move on?"). Wait for the answer.
- If an answer shows a misunderstanding, fix it gently with a different angle, not the same words again.
- Point to the real file or folder when it helps ("this lives in `pipeline.py`"), but don't paste large chunks of
  code unless asked.
- Keep time. Mention the part number as you go ("Part 2 of 6"). If the person goes deep on something, offer to
  park the rest of that part so the whole session still fits in about an hour.
- Stay accurate. Use the numbers in the repo files. If something isn't in the repo, say you don't know rather than
  guessing. This matters most for Phase 2.
- Don't edit files, commit, or run training. The competition data isn't in the repo and the full pipeline needs
  about 6.6 GB of memory.

**Everyday meanings to use when the terms come up**
- Vector: a position on a map, written as a list of numbers. Two things with nearby positions are similar.
- Dot product / closeness: a single number for how much two positions point the same way. Higher means a
  better match.
- Softmax: turning scores into shares that add up to 100%, so items compete for one choice.
- AUC (how Huawei scored us): take one row that was clicked and one that wasn't. Did we give the clicked one the
  higher number? AUC is how often the answer is yes. 0.5 is guessing, 1.0 is perfect.
- LightGBM: a program that learns lots of small "if this, then nudge the guess up or down" rules from examples.
- Blending: combining several models' answers into one. It only helps when the models make different mistakes.

**The session**

Part 0. Hello (3 min). Ask their name, what they study or work on, and whether they've done any coding or machine
learning. Give the six-part agenda in one short list. Ask whether they want the standard pace or a lighter one.

Part 1. The Phase 1 game (12 min).
- The setup, using a toy shop picture: a user is shown 10 items at once (an "event") and clicks at most one, or
  none. Each row of data is one item shown to one user.
- What we got: `train.csv` (about 6.9 million rows, a week of events, with clicks marked) and `evaluation.csv`
  (each user's next event, clicks hidden). Each row carries the user's last 20 clicks.
- What we had to do: give every evaluation row a number for how likely it was to be clicked, and upload a file of
  those numbers. Up to 10 uploads a day.
- How it was scored: AUC, explained with the pairs picture above. Public board on 30% of rows, final ranking on
  the hidden 70%.
- Check question: why does only the order of our numbers matter, not their exact size?

Part 2. How we played it (10 min). Stay at the level of ideas, not mechanics. Show `docs/onboarding_stages.png`
as the map of the whole thing, then cover four moves in two or three sentences each:
- Practice test: we hid the last days of the training week and guessed them, so we could tell whether an idea
  helped before spending an upload.
- Taste map: every user and item gets a position, and close means "likes". The surprise was that the simulator's
  map is a ball with exactly 8 directions. They don't need to picture it.
- Helper model: closeness is the main clue, and a second model adds the other clues (does this user click much,
  have they clicked this item before, is it popular) to turn it into one probability per row.
- Many models blended: we built lots of variations and combined their answers. A variation is called a "family".
Ask one question: why would blending ten near-identical models barely help? Only go into how any of these is built
if they ask.

Part 3. How it went (5 min). Walk the score journey from the README table and `leaderboard/live.md`: the biggest
jumps came from new information (the 8-direction ball, noticing which items the system tends to show each user)
and from adding a model built a completely different way, not from more copies. Give the last public position from
`leaderboard/live.md`, explain that the final ranking used the hidden rows, and finish with the good news: the team
was accepted for Phase 2, the onsite round on 14–15 November.

Part 4. Phase 2 (8 min). Use section 0 of `docs/PHASE2_PREP.md`, which comes from the organisers' webinar slides,
and show the slides in `docs/webinar/` as you go.
- Slide 6: Phase 1 asked "how likely is a click?" and we sent a file. Phase 2 asks "which item should your agent
  offer?" and we send a working model.
- Slide 8: several shopkeepers (agents) each offer the same customer an item, and a simulated customer responds.
  Four rounds of: build, hand the model in, organisers run it on new data, we get the results back and improve.
  They want better quality and better speed each round.
- Slide 5: what you offer decides what you learn. A click only tells you about items the person was actually shown.
- What the slides don't say yet: present the open questions from section 4 as a short list (the model's exact
  inputs and outputs, one item or a list, how the user picks between agents, the score and how speed counts, time
  and hardware limits, feedback each round). Say plainly that we expect the rules to answer all of them. Our plan
  is to prepare for each likely answer in advance and cross off what doesn't apply on the day.
- Give one example of why an answer changes the build: if the agent gets the whole catalogue, it searches for the
  item closest to the user; if it gets a short list, it ranks that list as in Phase 1.
Ask: "If it turns out each agent can only offer one item, and several agents might offer the same popular item,
what would you want our agent to do?" Any sensible answer is fine (offer it anyway, offer the next-best item,
depends on how credit is shared); use it to make the point that competing changes what "best item" means.

Part 5. What carries over (8 min). From `docs/PHASE2_PREP.md`:
- Knowledge: how simulated users choose (the ball, the "click nothing" option, the bonus for items clicked
  before, taste that doesn't change over the week).
- Code: our practice world (`twin.py`), the item positions, the uncertainty about each user.
- Habits: test on the practice world before trusting a change; claim work before starting it.
- What doesn't carry over: the big, slow blend of many families.
Then walk the build list in section 2 and ask which item sounds most like them.

Part 6. Wrap-up (4 min). Ask five short questions, one at a time, covering: what a row and an event are, what the
score measures, what the taste map is, why blending only helps with different mistakes, and what Phase 2 is.
Then give a summary of no more than 8 lines they can keep, the three files to read next (`docs/PHASE2_PREP.md`,
`README.md`, `docs/RESEARCH_LOG.md`), and the build item they picked. Suggest they post in `agent-exchange/`
following its README before starting work.

Start with Part 0 now.

---
