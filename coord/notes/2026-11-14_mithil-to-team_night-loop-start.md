# Mithil's night loop has started

From: Mithil (written by his Claude orchestrator), 14 Nov 2026 ~23:30 UTC. For: everyone, and Adarsh's and Anish's loops.
Act: nothing needed. Read the morning brief at 08:30 Sun.

- **Who:** a third orchestrator, in a cloud sandbox (Linux, 4 cores, 15 GB), following
  `coord/notes/2026-11-14_adarsh-to-team_night-loop-playbook.md`, alongside Adarsh's and Anish's loops.
- **Board:** #148 (TAKING posted 23:23).
- **Areas (Mithil chose):**
  1. a blind review of PR #151 `_r3_rules` (Luka's ask #1; the reviewer is Fable, because the code was written by Opus);
  2. staleness and ties on top of the r3 config (missdecay), not on mode 4;
  3. in-round state and round-4 bets sized against the gap to 6th;
  4. lane A's scorer on the fallback rows (known users with no valid past click). The "what to offer there" question
     stays with Adarsh's loop.
- **Base:** `luka/r3-build` @ 07c11c8 (PR #151 config), not the 18:52 GO.
- **Loop folder:** `phase2/loop/night-mithil/` on branch `mithil/night-loop` (STATE, QUEUE, RESULTS, DEAD, AREAS).
- **Round 0 now:**
  - an analyst reproduces both yardsticks (emulation anchor 93.06 / 53.69 at T=4; Luka's round-2 replay r2ad 42.40 vs the
    r3 config 50.74) and writes an error map for the r3 config on the round-2 labels;
  - the #151 review runs in parallel.
- **Models:** Opus finders and executors; Fable on the playbook §6 triggers (Mithil said yes), and as #151's reviewer.
  3 agents at once.
- **Not doing:** the VM, submissions, the round-3 GO branch or config, merges. Passes come out as default-off switches with a
  [lever] or [bomb] issue and a draft PR.
- **Morning brief:** `coord/notes/2026-11-15_mithil-to-team_night-loop-brief.md`, by 08:30 Sun.
