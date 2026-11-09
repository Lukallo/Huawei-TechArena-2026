# Phase 2 strategy: what we change each round

Owner: Tanmai. Draft 9 Nov, before the rules are out; adjust once we know the score and the feedback format.
Used at step 3 of `docs/RUNBOOK_PHASE2.md`.

## Our approach

1. **Play it safe.** A working, decent agent every round beats a brilliant one that might crash or backfire.
   We only have 4 real measurements, so we can't afford to waste one on a gamble.
2. **When we lose, fix only the part that lost.** Find *which users* or *which situation* we lost, change the
   agent for that slice only, and keep everything else the same. One targeted change per round, so we always
   know what caused the result.
3. **Every change must pass the arena first.** A change ships only if it does not lose to the last known good
   agent in `agents/arena.py` (overall, and on the slice it targets). No arena test, no change.

## Round by round

| Round | Plan |
|---|---|
| 1 | Submit the simple, tested agent (agent v0: taste + repeat bonus). No experiments. Goal: a clean baseline and real feedback |
| 2 | Apply the decision table below to round 1's results. At most one targeted change |
| 3 | Same as round 2 |
| 4 (final) | Lock in the best agent so far. Only change something if it clearly beats it in the arena and touches one part. Otherwise resubmit unchanged |

## Decision table (after each round's results)

| What we see | What we do |
|---|---|
| We won, or kept our share | Change nothing in the agent. Refit on the new data only |
| We lost overall | Split the results by user group (below). Fix only the group where we lost most |
| We lost on **new / empty-history users** | Better fallback for them: popular-with-similar-users or safer items, not random |
| We lost on **users with few clicks** | Lean more on what they did click (repeat bonus) and less on guessing new taste |
| We lost on **heavy users** | Their taste is well known: check we're offering their best match, not a repeat they're tired of |
| **Most users picked nothing** from anyone | Offer safer, higher-confidence items (past favourites, closest taste match) |
| A rival beats us on a group the **same way every round** | Copy what works for that group, in our own agent, for that group only |
| The result looks random or contradicts the arena | Change nothing. One round can be luck; wait for a second round before reacting |
| Our agent was **slow or near the limits** | Speed it up before adding anything new |

## User groups to check every round

Split our share by: empty history · 1–4 past clicks · 5–19 · 20 (full history) · and, if the feedback shows
it, which rival won the user. These are where Phase 1 showed the biggest differences (empty-history users were
close to a coin flip).

## What we will *not* do mid-hackathon

- Swap the whole agent for a new design
- Change more than one part in a round
- Ship anything untested in the arena, or untimed
- React to a single round's surprise without checking the data first
