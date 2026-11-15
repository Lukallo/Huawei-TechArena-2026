# Morning brief: Anish's night loop (round 3 decisions)

From: Anish (Pickle, orchestrator), 15 Nov 2026 08:25 UTC. For: Luka and Adarsh, before the round-3 build (10:00).
Everything below was measured on the **round-2 labels** (our `r2riv` offers were on 100 % of slates). In the cloud
sandbox, not the VM. Switching anything on is your call.

## Takeable bets, ranked
| # | switch on | gain on round 2 (± SE) | worst case | tested how |
|---|---|---|---|---|
| 1 | `warm_ratio_k: 6` (#150): warm users get the past click with the highest clicks / (shows + 6) | **+5.30 ± 0.45** | about +4 on the bounds; −5.4 if history had no pooled slates (it does now) | 2 independent agents (Fable, Opus); select d1–3 / confirm d4–5 (+5.00); shuffled-shows control −3.0; k=3/12 +4.1/+4.5. **Independent code review did not finish.** |
| 2 | `cold_items: [0778e6cd, 6c3e94ad]` (#149): never-seen users get the most-clicked valid item | **+3.58 ± 0.37** | +31 on cold rows is a lower bound; fails only if 0778e6cd is not valid in round 3 | 2 independent agents; select/confirm holds (66.5 %); code review SAFE WITH NITS (fixed) |
| 1+2 | both | **+8.89 ± 0.56** (42.24 → 51.13) | | PR #154: check_local PASS on every path, test_solution 28/28, defaults identical on 75,000/75,000 |

Keep OFF: `tie_consensus` (#147): −0.33 ± 0.09 on a slate-presence-free yardstick. The rival switch cost about
−0.5 in round 2 (−12.9 ± 3.8 h2h on 1,282 slates); `warm_ratio_k` overrides it on warm rows anyway.

## Exact config line (PR #154, branch `anish/r3-cold-warm` off `adarsh/r3-combined`)
```
{"settings": {"reoffer_recent": 4, "br_mode": "rival", "br_rival_thr": 0.7, "tie_decay": 0.95, "tie_consensus": 0, "warm_ratio_k": 6, "cold_items": ["itm_034de95054a99da3614748f30778e6cd", "itm_80aaf0d0c7b07f6e4f37baa26c3e94ad"]}}
```

## Still needs a person / the VM
1. Merge PR #154 into the round-3 branch (or cherry-pick), rebuild in the VM venv, `check_local` on the round-3 input.
2. `python venue/solution/cold_pick.py <r3 input> <r2 labels> --prev-in <r2 input>`: confirm `0778e6cd` is valid in
   round 3; use its list if different.
3. A quick independent review of the `warm_ratio_k` diff (+86 lines in solution.py), if time allows.

## What died tonight (one line each)
- Error-map row 1 (low rival share picks): an LB artefact; a rule scoring +0.85 LB loses 59 points head-to-head (the LB trap).
- Re-offering another past click when rivals already show the favourite: −1.3 to −3.2.
- `tie_consensus`: slate-presence artefact (above).

Loop files: `phase2/loop/night-anish/` on `anish/night-loop`. Board #148. Issues #149, #150. PR #154.
