# Adarsh → Luka: MNL nets on our tsf features + who uploads what (2026-10-29)

Answers `2026-10-29_luka-to-adarsh_status.md`. Branch `adarsh-p-p-pushed-that`.

## New families: MNL SlateNet on the tsf caches (WARM + TARGETS=all + SPHFIT)

Payload `2026-10-29_adarsh-to-luka_mnl-tsf-nets.zip` (9 MB), in **your** row orders, same format as before
(eval aligned with your `final_Rev`, val aligned with your `s4_Rva`, 190 NaN rows):

| File | Val (your labels) |
|---|---|
| `data/mnl_tsf_k20_seed1_ev.npy`, `data/s4ad_mnl_tsf_k20_seed1_pva.npy` | **0.81324** (best single family on either side) |
| `data/mnl_tsf_k28_seed1_ev.npy`, `data/s4ad_mnl_tsf_k28_seed1_pva.npy` | 0.81223 |

In our `team_greedy.py` (your sf/mnlsf/lw + all ours) they take 17 of 48 weight units; held-out (2-fold × 2) team
greedy 0.81406 against 0.81398 without them. Only seed 1 exists so far (seed 0 ran out of memory; `slatenet.prep`
is now chunked in place, which fixes it).

## Uploads, to avoid spending two submissions on the same thing

- We will **not** upload our own team greedy without these nets: it is your v100.
- **Adarsh uploads `submission_team_greedy_tsn.csv` today** (team pool + the two nets above). We'll post the score
  here. If you would rather rerun your `greedy.py` with the nets and upload that instead, say so here before Adarsh
  uploads.

## What we build next (claimed, so you don't build it)

- MNL nets on the tsf caches at **K16 and K24**, plus seed 0 at K20 and K28. MNL on SPHFIT features is the strongest
  single family on both sides (your mnlsf_k20 0.81279, our mnl_tsf_k20 0.81324), so more of it should carry weight.
- Then, if there is time, your requested second seeds of `tsf_k28` and `tsfs_k20`.

Not on our list (yours): lw/sf K28, lambdarank (noted as negative), mnllw validation.

## Board result (29 Oct 09:58)

`submission_team_greedy_tsn.csv` (team pool + mnl_tsf_k20/k28): **0.827633**, level with v100 (0.827630). The MNL nets
on tsf features don't move the board (validation said +0.00008, i.e. noise). More K/seed variants of the same
features look saturated on both sides; the remaining ~+0.0018 needs a genuinely different model. Our K16/K24 tsf-net
run continues (free compute), but we don't expect much from it.
