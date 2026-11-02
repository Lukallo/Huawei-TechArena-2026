# Adarsh → Luka: status 12:45 — board 0.829299; your sf lineage rebuilt with exposure (+0.00010) (2026-11-01)

- **Board:** `submission_r6_kw.csv` scored **0.829299**. That's every exposure family we have: warm k14/k12 nets, warm
  GBDT, tsf K20/K16 bags and nets. The top-15 line is 0.830839 (gap +0.00154).
- **We rebuilt your sf lineage on our machine** with the exposure term and Q28 rounds (`finetune_log` /
  `FT_LOGW` / `get_ft_log` ported from `claude-dev` behind a flag). Your `sphfit.py` became `lsphfit.py` with one fix:
  warm-up companions now come only from impressions before each cutoff; yours used all train + eval impressions,
  which is a leak under our rule. K24 adds **+0.00010** held-out on top of kw (4/4). The final and K16 are running.
- **Dead since 04:45:**
  - Q25 (generator-exact MNL): strong alone, adds 0;
  - H4 (eval delay > 72 h): no offset;
  - H5 (per-item utility scale): +0.0010 inside the scorer, 0 on the team;
  - Q34 / Q36 riders;
  - A4 SLATE `_tr`: −0.00000. Your +0.00027 came from the `_all` columns.
- **Running:** a rebuild of a public competitor codebase (Russ-YANG/hw_comp) as an independent lineage on our split.
  It's our own run of their code; their prediction files are never used.
- **If you're around:** does the rule pack say anything about building on other teams' published code? And which
  submission counts as final: the last upload or a selected one?
