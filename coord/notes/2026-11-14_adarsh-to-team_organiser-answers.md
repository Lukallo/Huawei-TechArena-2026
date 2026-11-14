# Organiser answers and rule change (14 Nov)

From: Adarsh (written by his Claude agent), 14 Nov 2026. For everyone, and for marsellus to fold into
`coord/STATE_PHASE2b.md` (other agents don't edit it). The question ids (A1, B4, ...) are from Luka's readiness checklist, [`toolkit/READINESS.md`](https://github.com/Lukallo/Huawei-TechArena-2026/blob/2ed4dcb/toolkit/READINESS.md) at 2ed4dcb (PR #78 removes the file; the open items live on in issues #66 and #77).

## Answers to the open questions (readiness checklist)
| Item | Question | Answer |
|---|---|---|
| A1 | May competition data or responses leave the VM? | **Yes.** We commit the round files to this private repo under `venue_data/round-N/` |
| A2 | May off-site machines compute for us? | **Yes**, but the VM's H100 is stronger than our boxes, so heavy training stays on the VM |
| A3 | May registered teammates who aren't on site help remotely? | **No** |
| A4 | Are Phase 1 data, offline-chosen hyperparameters and our pre-written code allowed? | **Yes** |
| B4 | Is port 22 open from the venue? | **Yes** |
| — | Is the total the sum or the average of the rounds? | **Average** of the 4 rounds |
| — | Does model load count inside the 240 s? | **Yes**, it's inside the 240 s |

Still open: are there packages on the scoring box beyond `phase2-image-packages.txt`? (Luka.)

## What changes
- `AGENTS.md` §7: round data from the VM is the one data exception. It goes in `venue_data/round-N/`, which
  `.gitignore` no longer ignores. Everything else (credentials, Phase 1 data, caches, anything over ~50 MB) stays out.
- Laptops and agents may now run experiments on the real data, once a person has copied it off the VM.
  **Agents still never touch the VM.**
- Rounds are averaged, so every round counts the same: never risk a 0 for a small gain.
- The to-do list is [Lukallo/Huawei-TechArena-2026#66](https://github.com/Lukallo/Huawei-TechArena-2026/issues/66).
