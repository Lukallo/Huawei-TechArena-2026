# Huawei TechArena 2026: Phase 2

We qualified for the top 15 in Phase 1 (counted public AUC 0.832914). Phase 2 is the onsite final:
**Dublin, 14–15 Nov 2026**. Check-in is at 10:00 Irish time on the 14th, at the Clayton Hotel Cardiff Lane.

**New here? Read [`AGENTS.md`](AGENTS.md) first.** It covers how we claim work so nobody builds the same thing twice.

## The task (what we know so far)
"Competing in the Intelligent Marketplace: Generative Sequential Recommendation Under Constraints."

- Our agent and the other teams' agents each offer **one item** to the same simulated user, and the user picks
  one of the offers or nothing.
- There are four rounds: develop, submit the model, it's scored on new data, the responses come back, and we learn
  from them.
- Inference has a time limit. Predictions not returned in time aren't scored.
- Training happens on one H100 VM per team. **No autonomous agents on the VM.**

Full details and sources: [`coord/STATE_PHASE2.md`](coord/STATE_PHASE2.md) and
[`docs/huawei_opening_webinar.pdf`](docs/huawei_opening_webinar.pdf). The full rules are only revealed on site.

## What is where
| Folder | What it is |
|---|---|
| [`coord/`](coord/) | **Start here.** Current state (`STATE_PHASE2b.md`), who's working on what (`CLAIMS.md`), roles (`ROLES.md`), notes between teammates (`notes/`) |
| [`phase2/`](phase2/) | Our Phase 2 agent: lane A offer scorer (`offer/`), lane B SASRec (`sasrec/`), lane C practice marketplace with rivals and a round runner (`market/`). Interface: `phase2/INTERFACE.md` |
| [`toolkit/`](toolkit/) | Tools that work whatever the rules turn out to be: time-limited inference, validation gate, data loader, GBDT and GPU net templates, cheat sheets, presentation skeleton. Plain-English map: `toolkit/PHASE2_CODE_MAP.md` |
| [`rehearsal/`](rehearsal/) | A timed dress rehearsal on Phase 1 data: runbook, round builder, scorer, example submission |
| [`docs/`](docs/) | Organiser material (webinar slides, FAQ) and the Phase 2 prep plan |
| [`phase1/`](phase1/) | Read-only archive of Phase 1: code, research log, the final recipe (`phase1/box/final/`), debrief, notes from every old branch (`phase1/docs/phase1-archive/`) |
| `make_synth.py` | Synthetic data in the Phase 1 format, used by every Phase 2 test |

## Quick start
```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python toolkit/test_valid.py && python phase2/market/test_market.py
```

## Who
Luka is the team lead and the organisers' contact. Luka and Adarsh assign roles and merge into `main`
(see [`coord/ROLES.md`](coord/ROLES.md)).
