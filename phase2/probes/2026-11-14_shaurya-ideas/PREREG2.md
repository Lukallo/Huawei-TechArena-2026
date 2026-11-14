# Round 2 of ideas: three whole replacement policies from the recommender literature (Shaurya, 14 Nov 2026, before any run)

The git commit time of this file is authoritative: it was pushed before any of these policies ran on the labels.

**Scope, chosen to avoid live claims:**
- Discovery run 11 (Adarsh, claimed 18:17) covers the segments the policy handles worst: cold users, no valid click,
  an expired favourite, thin history and ties. Those are **out of scope** here.
- This file tests **whole replacement pick rules** on the warm rows (users with a valid past click), each one built
  from a literature model rather than from mode 2's ordering.
- Analysis only: nothing in `venue/`, and nothing on `main`.

## Harness
`ideas.py`, the same harness as `PREREG.md`: Tanmai's `mode3_check` scoring, 12,121 rows, anchors M2
0.5113 / 0.5223 and TD +0.0054. Two additions, neither of which changes any existing output:
1. A policy may define `pick(u, t, f, ctx)` returning an item, instead of `key`. This is for rules that need every
   candidate at once, or that offer an item the user hasn't clicked.
2. **The fair head-to-head**, after round 1's lesson: the MNL passed vs M2 only because it picked items rivals had
   shown. Fair Δ(a, b) = mean of (hit_a − hit_b) over the rows where **both** picks are on the historical slate
   (rows with equal picks count as 0), with a user bootstrap of 1,000. In the real round our offer is always on the
   slate, so these rows are the like-for-like comparison.

Shared helper `repeat_quality(ctx)`, fitted on data before 12 Jan only. Training events are the clicked pooled
events of 7–11 Jan whose winner is among the user's as-of valid past clicks (features as-of each event).
- `f(k)`: how often the winner is the user's k-th most recent distinct past click (k capped at 10), add-one smoothed.
- `q(i)`: how often item i won when it was one of the candidates, Beta-smoothed toward the global rate with strength
  5.

## Policies (fixed now; ties go to (cnt, last), as in M2)
| branch | rule |
|---|---|
| `shaurya/rule-repeatq` | **Repeat consumption** (Benson, Kumar & Tomkins, WWW 2016): argmax of log q(i) + log f(k_i), where k_i is i's recency rank among the user's valid past clicks |
| `shaurya/rule-markov` | **First-order Markov next item.** T[a][b] counts how often a user's next click after a was b, over all users before 12 Jan. Candidates are the user's valid past clicks plus every valid successor of their last click. Pick argmax P(b \| last click) = T[a][b] / (Σ_b T[a][b] + 1); when every P is 0 it reduces to M2. The share of picks that aren't past clicks is reported |
| `shaurya/rule-borda` | **Borda rank aggregation** over four rankings of the valid past clicks: cnt, dec, recency of the last click, and q(i). The lowest rank sum wins |

## Decision rules (fixed now)
- **Promising:** fair Δ vs TD > 2 SE, **and** the team metric's pooled Δ vs TD ≥ −1 SE (not clearly worse in the
  replay).
- **Strong:** both > 2 SE vs TD.
- The ranking is by fair Δ vs TD. Reported, not deciding: everything vs M2 (the team's bar), per-day results, and the
  share of picks that differ.
- A promising rule is **not** proposed for the submission from this alone. It would need its own issue and a check
  on the round-2 labels.
