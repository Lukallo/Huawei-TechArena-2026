# derive_hits_r4.py: data-only alt_hits list (no model run)
Run on a laptop on the round's input folder (the files the organisers give: feedback_long.csv, x_pred.csv, catalog.csv):
    python derive_hits_r4.py /path/to/round-N-input --variant base
Last stdout line is the config fragment, e.g.  "alt_hits": ["itm_ec17...", "itm_80aa..."]   (--json prints just the list).
stderr shows the stats of each listed item and "head ok: True". If it says NOT OK (fewer than 2 live items with a
first-exposure win rate >= 10 %), ship without alt_hits.
Use: put the list into the C152 settings (e.g. phase2/r3prep/zip_with_config.py ZIP OUT '{"alt_hits": [...]}'), or
compare with phase2/r3prep/alt_hits_cmd.py's list (model-based): on round 2 both give [ec17, 80aa]; order does not
matter with 2 items (the code swaps a shown hit to the first UNSEEN listed hit).
Variants (PREREG.md): base = 2 head items (recommended unless RESULT.md says a tail variant passed); v1/v2/v3 append up
to 3 replacement items (fe win rate / rising last-day shows / blanket last-day shows); ctrl1-3 = matched random tails.
Runtime ~10 s, < 1 GB. Read-only on the input. Result on round 2: RESULT.md.
