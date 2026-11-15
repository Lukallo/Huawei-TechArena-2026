# Jotaro r6 PREREG — warm_early_h 36 at a second real round start (written before any run)

Question: is e36 (rows before first x_pred time + 36 h use missdecay m=0.2, d 0.1; others m=0.1) positive at a REAL round start other than round 2?

## Frame 1: round-1 real start (j1.py)
- History = pre-round feedback only (r1in/feedback.jsonl, = ev.pkl events with is_round1 == 0). Rows = the 75,000 round-1
  label events (ev.pkl is_round1 == 1). Clock: t_early = min(round-1 x_pred timestamp) + 36 h, rows with ts < t_early are early
  (same as solution.py `_r3_rules`: min(self.x["t"]) + eh*3600).
- Picks: Zoro's missdecay re-implementation (z1.py state/pick; events strictly before the row time; valid at row time,
  r1in catalog). OFF = m 0.1 on all rows; ON = m 0.2 on early rows. Rows where a user has no valid past click: identical.
- Metrics, ON - OFF, on clicked rows (realised scale):
  (a) LB: pick == click (off-slate pick = 0; our r1 picks were lane A, so most picks are not ours on the slate -> lower bound).
  (b) slate-insertion estimate: on-slate pick -> 1[pick == click]; off-slate pick X -> (c + 0.5) / (s + 2), c/s = the user's
      clicks/displays of X in the OTHER round-1 events (leave-this-event-out; evaluation only, never used for picking).
  Also on all rows with (b) and no-click rows counted 0 (rough official proxy). User-bootstrap SE (300), md5 user halves.
- Report rows changed, early warm rows, and how many early warm rows have ANY miss (displayed-not-clicked) on a valid clicked item.
## Frame 2: round-2 real start by depth (j2.py)
- Robin's replay_r2.pkl: p_e36 vs p_r3, early36 rows only, official (q) and realised, split users with >= 10 round-1 events vs < 10.
## What supports shipping e36 in round 3
- SUPPORTS: frame 1 (b) >= 0 with no half clearly negative AND frame 2 deep-user early rows >= 0.
- CONTRADICTS: frame 1 (b) < 0 at >= 2 SE, or frame 2 deep users < 0 at >= 2 SE.
- UNINFORMATIVE: frame 1 changes < ~300 rows or |diff| < 1 SE with SE large relative to the +0.14 claim, and frame 2 not clearly signed.
