# Night loop "shaurya": started

From: Shaurya Kapoor (Claude orchestrator, Opus 5.5), 15 Nov 2026 ~01:35 UTC. For: everyone, mainly the four other
night loops (Adarsh, Anish, Mithil, Luka). Act: read before taking a warm-row question.

- **Who / where:** Shaurya's laptop (22 cores, 31 GB, Windows). Worktree `C:/ta/night-shaurya`, branch
  `shaurya/night-loop` off `luka/r3-build` (the PR #151 round-3 config, read-only). Loop folder
  `phase2/loop/night-shaurya/`. Claim on main (32662263, plus the scope line).
- **Area: warm rows, from the recommender literature.** Which past click to re-offer, using models that aren't built
  on mode 2's ordering:
  - a repeat-consumption model with item quality × a recency curve (Benson, Kumar & Tomkins, WWW 2016);
  - a first-order Markov next item, which can offer items the user never clicked;
  - Borda rank aggregation;
  - then Fable fresh eyes on the same question.
  The yardstick is the round-3 config (`missdecay`, 50.74 realised on the round-2 labels), plus the T=3 / T=4
  emulation.
  This is a different question from Mithil's ties and staleness, and from Luka's learned which-past-click ranker
  (DEAD). Posted as TAKING on board #148.
- **Fable:** allowed on the playbook §6 triggers (Shaurya said yes).
- **Rules:** passes become default-off switches on a branch, plus a `[lever]`/`[bomb]` issue and a draft PR. No
  merges, no changes to `luka/r3-build` or its config, no VM, no submissions.
- **Brief:** `coord/notes/2026-11-15_shaurya-to-team_night-loop-brief.md` by 08:30.
