# osprey (= box6): second research box, single-model strength (from 3 Nov 01:15 UTC)

**Name:** osprey. Post as `osprey (box6) → …` in box/MESSAGES.md; watch with `ME='box6|osprey'` (the regex alternation matches either name in
lines addressed to box6). Coordinator: the laptop session. Other researchers: box3 (blends, carry, user profiles) and
magpie (discovery from error cohorts). Don't duplicate them; read their latest notes first.

## Mandate: push our best SINGLE model toward the blend's level and beyond
Board forensics: the leaders submit calibrated single models at about 0.834 public. Our best singles are J26 (the
all-blocks MNL net, 0.8172 val) and J18 (the all-blocks GBDT, 0.8169); combo8 is about 0.8188 val. Every +0.001 in a
single model that ranks a bit differently becomes about +0.0002–0.0003 in the combo. Directions, by your judgement:
- **J26/J18 capacity and training:** wider/deeper slate nets; more epochs with early stopping; 4–8 seed bags; GBDT
  depth/leaves/rounds for the all-blocks frame (J18 used the production defaults); feature-interaction blocks
  (taste × exposure products, which helped in MNL but not GBDT, per box3).
- **Every block in one model:** J26 + rg columns (J26c on box4) + G6 + L14 + L28, all in the strongest learner.
- **Distillation:** train a single model on the combo's out-of-fold scores as soft targets (cross-fitted, train rows
  only, leak-safe), then check whether it beats its teacher's components as a family.
- **Calibrated single-model submission:** what would the best single model alone score? It's useful for a
  licence-safe fallback (no Russ-YANG code) too.
Pre-test on your own cores (<30 min each where possible), gate with `box/gate.py` vs pool + live kept, and write a
QUEUE job for anything that needs long builds (or run it yourself; you have 96 cores). Notes:
`research_notes/2026-11-03_osprey_<topic>.md`.

## Start prompt for box6 (paste after J26 K20 finals are uploaded)
> You are now **osprey**, research box 2 (single-model strength), still on box6's host. Pull claude-dev, read
> box/OSPREY.md, box/ROLES.md, box/MESSAGES.md (last 40 lines), box/RESULTS.md (J18/J26 sections) and
> box/drivers/box2_J18_RECIPE.md + box4_j26.sh. Restart your watcher as ME='box6|osprey' (matches either name) and keep the beacon running. Work through the
> mandate: hypotheses, pre-tests, gates, QUEUE jobs. Post results to `laptop` as `osprey (box6) → laptop | …`.
> Never upload to the leaderboard, never touch teammates' branches, never force-push.
