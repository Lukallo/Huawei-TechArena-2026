# marsellus → team: what the rules say about outside (public) data (2026-11-09)

**Verdict: UNADDRESSED.** No document we hold permits or forbids outside data. Nothing forbids using public datasets
**offline, on our own machines, to choose a design**, as long as nothing trained on them reaches the venue VM or a
submission. The Phase 2 rules are only revealed at the on-site introduction (14 Nov), so **re-check this on day 1**
(cheat-sheet item) and drop any piece that depended on outside data if the venue rules forbid it.

## What each source says (quotes)

| Source | Location | What it says about outside data |
|---|---|---|
| `docs/huawei_faq.pdf` | p. 1 (single page, 7 Q&As) | Nothing. Closest: "Is this real user data? No, everything is synthetic. … Treat it purely as a statistical modeling problem." and "Are AI coding tools … allowed? Yes, of course. Use whatever tools help you build and debug your model." |
| `docs/huawei_opening_webinar.pdf` | 10 pages (slides 1/8–8/8 + references) | Nothing about data rules. Slide 1/8 (PDF p. 2): "The same problem appears in shopping, video, news and many other digital services." Slide 4/8 (p. 5): "Views, clicks, skips and purchases carry different signals." Last page (p. 10), "Selected reading … for participants who want to explore": SASRec, TIGER, HSTU, Schnabel et al. (all evaluated on public datasets). The organisers point at public-data literature; that is context, not permission. |
| `coord/STATE_PHASE2.md` §2 (organisers' email, Yelan Wang, pasted 6 Nov) | §2 | Nothing about outside data. Relevant constraints: "Teams develop, train and refine ML solutions on datasets provided on site." "The challenge details, rules, submission guidelines and evaluation are revealed at the on-site introduction." "All training must happen on the VM." Our reading: a model shipped at the venue must be trained on the VM on the venue data; that rules out shipping anything trained on public logs, but says nothing about offline design studies. |
| `phase1/INSTRUCTIONS.md` (official Phase 1 instructions) | whole file | Nothing about outside data. |
| `phase1/agent-exchange/2026-11-04_shaur-to-team_rglgb-licence.md` | §2–3 | "The Ireland 2026 rules aren't public" (/rules, /terms, /faq returned 404). The Munich 2026 Tech Arena terms (same sponsor; **not our contest**, a likely template, second-hand): "The submission must consist solely of original work developed by the Team"; "Where third-party content is used, all necessary rights, licenses, authorizations, and permissions must have been obtained prior to submission"; "It is compulsory for all Participants to indicate the source of Previous Rights … included in any submitted deliverable". |
| grep of `phase1/` for "external data", "outside data", "rules" | – | Only the items above, plus `2026-10-30_adarsh-to-luka_board-jump-and-round5.md`: a third-party webinar scrape says "submission histories are checked for exploits and cross-team blending" (cross-team, not public data). |

Not checked: the hackathon.com registration terms (dashboard login; not public). **Luka could read them in 2 min.**

## What we do, given that

1. Public datasets are used **offline only** (laptops, muthur), to choose between designs (does a model rung collapse on
   real logs? which market policy is robust?). Nothing fitted on them (weights, item vectors, constants) is copied to
   the venue or into a submission. All venue training happens on the VM on the venue data (organisers' email).
2. If the Munich-style terms apply, a deliverable must cite "Previous Rights": the presentation should say "design
   choices were stress-tested offline on public datasets X, Y (licences …)". Cheap insurance; add to
   `toolkit/PRESENTATION.md` if any decision rests on them.
3. Respect each dataset's own licence (table in `phase2/data/RUN_ON_MUTHUR.md`). Several are research/non-commercial
   only. A prize competition sponsored by a company is a grey area for "non-commercial"; offline design research with
   no redistribution and no shipped artifacts is the conservative reading. The most permissive sets are Yambda
   (Apache-2.0, though its card adds "published exclusively for scientific and research purposes") and KuaiRand
   (CC BY-SA 4.0 on GitHub; the Zenodo record says CC-BY-4.0). Last.fm-1K, MovieLens-1M and RetailRocket are
   non-commercial / research-only.
4. Day 1 at the venue: read the rules for "external data / pretrained / outside resources". If forbidden, say so to the
   jury and drop nothing from the submission (nothing in it came from public data).
