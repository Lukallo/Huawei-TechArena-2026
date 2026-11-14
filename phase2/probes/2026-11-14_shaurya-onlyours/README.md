# #131: how often does an item only WE offered win? (mode-4 break-even 31.9 %)

Analysis only. Context: issues #130 (mode-2 error map, §7) and #131. Written by an executor subagent of Shaurya's session.

- `onlyours.py`: for each clicked pooled row of a round, our offer's win rate on rows where we were likely the only
  team offering it (proxies: no rival offered it that day, rival share of the user's earlier slates, past click or
  not, slate size), the paired check "our switched item vs the mode-2 pick on the same rows", and (`--analogue`)
  rarely-offered own past clicks by click count. The full usage is in its docstring.
- `core.py`: shared helpers (`cl_se` = user-clustered SE, delta method; matches a user bootstrap).
- `r2switch.py`: describes how our submitted round-2 file differs from mode 2 (32.4 % of warm rows; 22.5 % of the
  differences are not valid past clicks). `python -I r2switch.py <S>`.
- `out_r1.md`: the round-1 dry run.

Data: `git archive origin/luka/round1-labels venue_data | tar -x -C $S`, then run from the repo root with `-I`.

**Round-3 rule (set on #131 before the round-2 labels):** mode 4 stays on only if, in the round-2 labels, (1) switched rows
win at least as often as the mode-2 pick on the same rows AND (2) switched items no rival offered that day win >= 31.9 %.
Otherwise ship mode 2 + tie_decay, or allow switches only to own past clicks with 3+ clicks.
