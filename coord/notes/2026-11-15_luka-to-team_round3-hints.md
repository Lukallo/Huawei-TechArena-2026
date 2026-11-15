# Round 3 organiser hints (15 Nov, relayed by Luka)

**Round 3 hints (organisers, 15 Nov ~12:00, relayed by Luka), verbatim:**

1. "The displayed slates in feedback aren't just your history, they are everyone's."
2. "You are scored on a probability, not guessing the exact item"
3. "Optimise for the best item per user and time, not the best item overall"
4. "Not every row deserves the same compute, but every row deserves an answer, prioritise, send your confident predictions first, spend remaining clock on rows where your fast model can't separate the top candidates, keep a watchdog that flushes fallback answers for whatever's left before time runs out, you may answer rows in any order but each row only once."

**First read (Luka's laptop session):**
- **(1)** In the feedback, a displayed slate is the pooled slate, i.e. every team's offers, not ours alone. This matters most for round 4: its feedback will contain round 3's pooled slates, so "shown-not-clicked" and exposure counts include other teams' offers.
- **(2)** This confirms the decoded official metric: an expected probability (share of P(chosen)), not a hit/miss. Optimise the expected share per row.
- **(3)** Picks must be per user and per row time (validity windows, the time since the user's last pick, decay), not one global item. Our round-3 rule already does this for warm users (last valid pick at the row time). Cold users get the best item per time window.
- **(4)** An anytime answer pattern: yield confident rows first and keep a fallback watchdog. Round-3 r3c computes everything in ~17-20 s, so it is far inside 240 s. Any round-4 model must keep a watchdog.
