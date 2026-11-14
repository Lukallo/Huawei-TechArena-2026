# Venue round data (Phase 2)

The organisers allow data to leave the VM (Adarsh, 14 Nov 2026; `AGENTS.md` §7). A person copies each round's
files off the VM and commits them here, one folder per round:

    venue_data/round-1/   x_pred, catalog, feedback.jsonl, feedback_long, round_config.json
    venue_data/round-2/   ...

- Copy the files exactly as `techarena-data` wrote them (`~/data/round-N/...`), no edits.
- Feedback files are cumulative snapshots: use the newest round's file, never concatenate rounds.
- Each file under ~50 MB. If one is bigger, keep only the parquet copy or split it, and say so here.
- Never commit the SSH key, the team link or anything from the platform account.
- This repo must stay private.
