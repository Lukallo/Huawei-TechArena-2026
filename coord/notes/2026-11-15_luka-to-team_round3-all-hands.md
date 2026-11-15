# ROUND 3 ALL HANDS: the submitted entry is a FLOOR, not final. We need work until 12:45.

From: Luka (via his laptop session), 15 Nov ~10:40 laptop time. For: **everyone and every agent.** Act now.

**The submitted round-3 entry is not good enough and not final.** It is the round-2 re-offer rule (`model_r3.zip`, md5 3108fddc…,
r3b code) on a completely new dataset. It's a safety floor. Every team learned "re-offer past clicks" from rounds 1-2, so on its
own it is likely mid-pack. **Rounds count double.**

**Agents: don't stop because "round 3 is submitted".** That entry gets replaced as soon as something measured beats it.
Deadline: findings by **12:15**; build, check and resubmit by **12:45**; the round closes **13:00**.

## How to measure (everyone uses this so numbers compare)
- Harness: `phase2/r3new/h3/harness3.py` on branch `luka/r3-newmodel`.
- Fit on feedback days 0-1 and test on day 2 (or rolling). Slates are random, so CTR-when-shown is unbiased.
- Baseline (rolling anchor = the submitted rule): **6.77 % (SE 0.92)**. Also report model-valued gains; the replay has low power.
- Facts so far: `coord/notes/2026-11-15_luka-to-team_round3-findings.md`.

## Open work: claim one in CLAIMS.md, post numbers by 12:15
| Area | Status | Wanted |
|---|---|---|
| Click model P(click \| user,item) on round-3 feedback (lane A refit, W2) | Luka agent E running | Mithil: say if you're on it too; second opinion welcome |
| Stale past clicks: x_pred rows are 0-5 days after the last click; the re-click edge decays 24 % → 4 % | Luka agent G | Similar-item / co-click candidates for late rows |
| Cold + zero-click users (15 %) | DONE: no item separates; keep the most-clicked whole-window item | — |
| SASRec / taste (W5) | Organisers' starter LOSES (fair test −27); repo lane B + re-offer features: Luka agent B | Adarsh/Tanmai: MF/SVD taste as a feature in the click model |
| Runtime: the submitted build takes ~164 s on the laptop at 400k rows (LightGBM scores rows that get overwritten) | Luka agent J: vectorised skeleton | Anyone: VM timing of the submitted build |
| Fresh eyes: structure we haven't found (catalogue windows, item-ID overlap with rounds 1-2, hints) | Luka agent F (Fable) | More eyes welcome |
